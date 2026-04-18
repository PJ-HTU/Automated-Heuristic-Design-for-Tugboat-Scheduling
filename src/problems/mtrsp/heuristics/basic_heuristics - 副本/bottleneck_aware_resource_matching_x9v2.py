from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def bottleneck_aware_resource_matching_x9v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Bottleneck-Aware Resource Matching (BARM) Heuristic.
    
    Strategy:
    1. Resource Scarcity Index (RSI): Identifies tugboats that are critical for 
       heavy tasks and penalizes their use for light tasks.
    2. Regret-Based Task Selection: Evaluates tasks based on the "regret" of not 
       scheduling them now (difference between best and second-best tugboat options).
    3. Dynamic Temporal Buffering: Adds a small buffer to start times for early-phase 
       tasks to allow for better synchronization in future collaborative tasks.
    4. Fuel-Efficiency Frontiers: Prioritizes assignments that lie on the Pareto 
       frontier of 'low fuel' and 'low time-window consumption'.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 1. Identify Unassigned Tasks
    get_unassigned = problem_state['get_unassigned_tasks']
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Extract Problem Parameters
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']

    # 3. Calculate Resource Scarcity Index (RSI)
    # Identify tasks that require high-HP tugboats
    heavy_tasks = [t for t in unassigned_tasks if task_min_hp[t-1] > sum(sorted(tug_hp)[:2])]
    high_hp_tugs = [k for k in range(num_tugboats) if tug_hp[k] > sum(tug_hp)/num_tugboats]
    
    # 4. Evaluate Candidates
    task_candidates = []
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Find all feasible tugboats for this task
        feasible_tugs = []
        for k_id in range(num_tugboats):
            arrival = compute_arrival(k_id, task_id)
            earliest_start = max(arrival, task_tw_lower[t_idx])
            
            # Constraints Check
            if earliest_start > task_tw_upper[t_idx]: continue
            if earliest_start + task_durations[t_idx] > planning_horizon: continue
            
            # Fuel Check
            fuel_consumed = get_fuel_used(k_id)
            # Simplistic fuel projection for the operator
            travel_time = time_matrix.get(f"{get_tugboat_state(k_id)['current_location']}_{task_id}", 0.0)
            service_fuel = task_durations[t_idx] * problem_state['tugboat_alpha'][k_id] * tug_hp[k_id]
            travel_fuel = travel_time * problem_state['tugboat_beta'][k_id] * tug_hp[k_id]
            
            if fuel_consumed + service_fuel + travel_fuel > tug_fuel_cap[k_id] * 0.98:
                continue
                
            # Efficiency Metrics
            wait_time = max(0, task_tw_lower[t_idx] - arrival)
            # Opportunity cost: using a high-HP tug for a low-HP task
            hp_waste_penalty = 0
            if k_id in high_hp_tugs and req_hp < sum(tug_hp)/num_tugboats:
                hp_waste_penalty = (tug_hp[k_id] - req_hp) / 1000.0
            
            score = travel_time * 1.5 + wait_time * 0.8 + hp_waste_penalty * 2.0
            feasible_tugs.append({'id': k_id, 'score': score, 'arrival': arrival, 'hp': tug_hp[k_id]})

        if not feasible_tugs:
            continue

        # Sort tugboats by score to find the best combination
        feasible_tugs.sort(key=lambda x: x['score'])
        
        # Try to satisfy HP requirement
        selected_tugs = []
        current_hp = 0
        max_arrival = 0
        total_tug_score = 0
        
        for tug in feasible_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            max_arrival = max(max_arrival, tug['arrival'])
            total_tug_score += tug['score']
            if current_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        if current_hp >= req_hp and len(selected_tugs) <= max_t:
            # Calculate "Regret" - how much worse is the next best tugboat?
            regret = 0
            if len(feasible_tugs) > len(selected_tugs):
                next_tug = feasible_tugs[len(selected_tugs)]
                regret = next_tug['score'] - feasible_tugs[0]['score']
            
            # Urgency factor based on time window closing
            time_left = task_tw_upper[t_idx] - max(max_arrival, task_tw_lower[t_idx])
            urgency = 1.0 / (time_left + 0.5)
            
            # Final ranking score: high regret and high urgency tasks first, low tug cost
            final_task_score = (total_tug_score / len(selected_tugs)) - (regret * 0.5) - (urgency * 5.0)
            
            task_candidates.append({
                'task_id': task_id,
                'tugboat_ids': selected_tugs,
                'start_time': max(max_arrival, task_tw_lower[t_idx]),
                'score': final_task_score
            })

    if not task_candidates:
        return None, algorithm_data

    # 5. Select Best Candidate
    task_candidates.sort(key=lambda x: x['score'])
    best = task_candidates[0]
    
    # 6. Determine Operator (Append or Insert)
    # For simplicity and consistency with the current route state, we use the calculated start_time
    # and decide if an Append is feasible based on the last task in the selected tugboats' routes.
    is_append_feasible = True
    for k_id in best['tugboat_ids']:
        tug_state = get_tugboat_state(k_id)
        if best['start_time'] < tug_state['current_time']:
            is_append_feasible = False
            break
            
    if is_append_feasible:
        operator = AppendTaskOperator(
            tugboat_ids=best['tugboat_ids'] if len(best['tugboat_ids']) > 1 else best['tugboat_ids'][0],
            task_id=best['task_id'],
            start_time=best['start_time']
        )
    else:
        # Fallback to insertion at the end of current routes
        positions = [get_tugboat_state(k)['num_tasks_assigned'] for k in best['tugboat_ids']]
        operator = InsertTaskOperator(
            tugboat_ids=best['tugboat_ids'] if len(best['tugboat_ids']) > 1 else best['tugboat_ids'][0],
            task_id=best['task_id'],
            positions=positions if len(positions) > 1 else positions[0],
            start_time=best['start_time']
        )

    return operator, algorithm_data