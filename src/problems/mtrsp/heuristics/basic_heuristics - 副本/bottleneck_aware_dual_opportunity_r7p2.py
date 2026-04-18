from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def bottleneck_aware_dual_opportunity_r7p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Bottleneck-Aware Dual-Opportunity (BADO) Heuristic.
    
    Strategy:
    1. Identify 'Bottleneck Tasks' by analyzing spatio-temporal density.
    2. Use Opportunity Cost scoring to evaluate tugboat-task assignments.
    3. Match HP requirements using a 'Tightness' penalty to preserve heavy assets.
    4. Balance travel fuel with 'Slack Preservation' for future flexibility.
    """
    
    # Extract problem state
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    planning_horizon = problem_state['planning_horizon']
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Pre-calculate Task Density (Bottleneck Detection)
    # Tasks with overlapping time windows and similar locations are bottlenecks
    task_density = {tid: 0 for tid in unassigned_tasks}
    for i in unassigned_tasks:
        for j in unassigned_tasks:
            if i == j: continue
            # Check for time window overlap
            overlap = min(task_tw_upper[i-1], task_tw_upper[j-1]) - max(task_tw_lower[i-1], task_tw_lower[j-1])
            if overlap > -1.0: # Significant overlap or proximity
                dist = time_matrix.get(f"{i}_{j}", 2.0)
                task_density[i] += 1.0 / (dist + 0.5)

    # 2. Evaluate Candidates
    candidates = []
    
    # Calculate global HP needs to determine asset scarcity
    remaining_high_hp_tasks = sum(1 for tid in unassigned_tasks if task_min_hp[tid-1] > sum(tug_hp)/num_tugboats)
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        tugboat_availabilities = []
        for k_id in range(num_tugboats):
            state = get_tugboat_state(k_id)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            arrival_time = curr_time + travel_time
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            
            # Feasibility checks
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            finish_time = earliest_start + task_durations[t_idx]
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
                
            # Fuel check
            travel_fuel = travel_time * tug_beta[k_id] * tug_hp[k_id]
            service_fuel = task_durations[t_idx] * tug_alpha[k_id] * tug_hp[k_id]
            return_fuel = time_to_depot * tug_beta[k_id] * tug_hp[k_id]
            
            # Simplified fuel check (incremental)
            if travel_fuel + service_fuel + return_fuel > tug_fuel_cap[k_id] * 0.95:
                continue
            
            # Scarcity Penalty: Don't use big tugs for small tasks if big tasks remain
            hp_waste = max(0, tug_hp[k_id] - req_hp)
            scarcity_penalty = 0
            if tug_hp[k_id] > 4000 and remaining_high_hp_tasks > 0 and req_hp < 3000:
                scarcity_penalty = 50.0
            
            # Individual Score: Combination of travel and wait time
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            score = (travel_time * 1.2) + (wait_time * 0.8) + scarcity_penalty
            
            tugboat_availabilities.append({
                'id': k_id,
                'score': score,
                'arrival': arrival_time,
                'hp': tug_hp[k_id]
            })
            
        if not tugboat_availabilities:
            continue
            
        # 3. Greedy Selection for the specific task
        tugboat_availabilities.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        total_tug_score = 0.0
        
        for t_info in tugboat_availabilities:
            selected_tugs.append(t_info['id'])
            current_hp += t_info['hp']
            latest_arrival = max(latest_arrival, t_info['arrival'])
            total_tug_score += t_info['score']
            if current_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        if current_hp >= req_hp:
            start_time = max(latest_arrival, task_tw_lower[t_idx])
            
            # Calculate Opportunity Cost (Regret)
            # Difference between this best set and the next best available tug if possible
            best_avg_score = total_tug_score / len(selected_tugs)
            
            # Final Selection Priority
            # We want: Low avg_tug_score, High task_density (bottleneck), Low start_time
            priority = (best_avg_score * 1.5) - (task_density[task_id] * 10.0) + (start_time * 0.5)
            
            candidates.append({
                'tugs': selected_tugs,
                'task_id': task_id,
                'start_time': start_time,
                'priority': priority
            })

    if not candidates:
        return None, algorithm_data

    # Sort candidates by priority (lower is better)
    candidates.sort(key=lambda x: x['priority'])
    best = candidates[0]
    
    # Decide between Append and Insert (usually Append for greedy construction)
    # Check if this task can actually be appended at the end of all selected routes
    can_append = True
    for k_id in best['tugs']:
        state = get_tugboat_state(k_id)
        if best['start_time'] < state['current_time']:
            can_append = False
            break
            
    if can_append:
        operator = AppendTaskOperator(
            tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
            task_id=best['task_id'],
            start_time=best['start_time']
        )
    else:
        # Fallback to insertion at the end (safest for consistency)
        positions = [len(current_solution.routes[k]) for k in best['tugs']]
        operator = InsertTaskOperator(
            tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
            task_id=best['task_id'],
            positions=positions if len(positions) > 1 else positions[0],
            start_time=best['start_time']
        )
        
    return operator, algorithm_data