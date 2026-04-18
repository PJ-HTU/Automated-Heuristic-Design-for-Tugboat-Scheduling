from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatiotemporal_opportunity_regret_k9L2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Opportunity Regret (STOR) Heuristic.
    
    Strategy:
    1. Multi-tier Regret: Evaluates the cost difference between the best and second-best 
       tugboat combinations for each task to identify 'critical' assignments.
    2. Asset Opportunity Cost: Penalizes using high-HP tugboats for low-HP tasks 
       based on the remaining demand for heavy lifting.
    3. Spatial Gravity: Prefers routes that end near clusters of unassigned tasks.
    4. Adaptive Horizon Scaling: Adjusts the weight of fuel vs. time-slack as the 
       planning horizon progresses.
    """
    
    # Extract problem state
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
    
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Calculate global statistics for opportunity cost
    remaining_high_hp_demand = sum(task_min_hp[t-1] for t in unassigned_tasks if task_min_hp[t-1] > sum(tug_hp)/num_tugboats)
    time_progress = problem_state.get('time_progress', 0.0)
    horizon_ratio = time_progress / planning_horizon if planning_horizon > 0 else 0

    # Calculate current state of all tugboats
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    task_candidates = []

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # 1. Find all feasible tugboats for this specific task
        feasible_for_task = []
        for ts in tug_states:
            k_id = ts['id']
            # Travel time from current location to task entrance
            travel_time = time_matrix.get(f"{ts['loc']}_{task_id}", 0.0)
            arrival_time = ts['time'] + travel_time
            
            # Constraints: Time Window, Planning Horizon, and Fuel
            start_time = max(arrival_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            finish_time = start_time + task_durations[t_idx]
            to_depot_time = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + to_depot_time > planning_horizon: continue
            
            # Fuel check (approximate)
            service_fuel = task_durations[t_idx] * tug_alpha[k_id] * tug_hp[k_id]
            travel_fuel = travel_time * tug_beta[k_id] * tug_hp[k_id]
            if ts['fuel_rem'] < (service_fuel + travel_fuel + (to_depot_time * tug_beta[k_id] * tug_hp[k_id])):
                continue
            
            # Scoring individual tugboat for this task
            # Fuel cost + Opportunity cost of using a big tug for a small task
            fuel_cost = (travel_fuel + service_fuel) / 100.0
            hp_waste = max(0, tug_hp[k_id] - (req_hp / max_t)) / 1000.0
            hp_opp_cost = hp_waste * (1.0 + (remaining_high_hp_demand / 10000.0))
            
            # Spatial gravity: distance from task exit to other unassigned tasks
            exit_loc = task_id
            dist_to_others = 0
            if len(unassigned_tasks) > 1:
                others = [u for u in unassigned_tasks if u != task_id]
                dist_to_others = sum(time_matrix.get(f"{exit_loc}_{u}", 2.0) for u in others) / len(others)
            
            score = fuel_cost + hp_opp_cost + (dist_to_others * 0.5)
            feasible_for_task.append({'id': k_id, 'score': score, 'start': start_time, 'hp': tug_hp[k_id]})

        if not feasible_for_task:
            continue

        # 2. Form best combinations (Greedy approach for the subset)
        feasible_for_task.sort(key=lambda x: x['score'])
        
        combinations = []
        # We try to find the best and second-best combinations to calculate regret
        # This is simplified: we look at different starting tugboats
        for start_idx in range(min(3, len(feasible_for_task))):
            selected = []
            current_hp = 0
            max_start = 0
            total_score = 0
            for i in range(start_idx, len(feasible_for_task)):
                t_info = feasible_for_task[i]
                selected.append(t_info['id'])
                current_hp += t_info['hp']
                max_start = max(max_start, t_info['start'])
                total_score += t_info['score']
                if current_hp >= req_hp or len(selected) >= max_t:
                    break
            
            if current_hp >= req_hp and len(selected) <= max_t:
                combinations.append({'tugs': selected, 'score': total_score, 'start': max_start})

        if not combinations:
            continue
            
        combinations.sort(key=lambda x: x['score'])
        best = combinations[0]
        # Regret is the difference to the second best combination
        regret = (combinations[1]['score'] - best['score']) if len(combinations) > 1 else (best['score'] * 0.5)
        
        # Urgency adjustment
        slack = task_tw_upper[t_idx] - best['start']
        urgency = 1.0 / (slack + 0.1)
        
        # Final ranking: High regret and high urgency tasks first
        rank_score = regret * 0.7 + urgency * (1.0 + horizon_ratio)
        task_candidates.append({'task_id': task_id, 'tugs': best['tugs'], 'start': best['start'], 'rank': rank_score})

    if not task_candidates:
        return None, algorithm_data

    # Select task with highest rank score (highest regret/urgency)
    task_candidates.sort(key=lambda x: x['rank'], reverse=True)
    best_task = task_candidates[0]
    
    # Create Operator
    operator = AppendTaskOperator(
        tugboat_ids=best_task['tugs'] if len(best_task['tugs']) > 1 else best_task['tugs'][0],
        task_id=best_task['task_id'],
        start_time=best_task['start']
    )
    
    return operator, algorithm_data