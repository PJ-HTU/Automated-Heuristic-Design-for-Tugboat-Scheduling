from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatiotemporal_opportunity_cost_q7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Opportunity Cost Heuristic (STOC).
    
    Strategy:
    1. HP-Class Protection: Prevents high-HP tugboats from being wasted on low-HP tasks.
    2. Regret-based Task Selection: Prioritizes tasks that have limited efficient tugboat options.
    3. Spatio-Temporal Gap: Minimizes the sum of travel time and unavoidable idle time.
    4. Geographic Reach: Prefers tasks that end in 'central' locations to maintain future flexibility.
    """
    
    # 1. Extract environment data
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

    # 2. Pre-calculate Instance Statistics for HP-Class Protection
    avg_task_hp = sum(task_min_hp) / num_tasks
    median_tug_hp = sorted(tug_hp)[num_tugboats // 2]
    
    # 3. Evaluate Tugboat States
    tugboat_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tugboat_states.append({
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
        
        # Find all feasible tugboats for this specific task
        feasible_tugs_for_task = []
        for tug in tugboat_states:
            travel_time = time_matrix.get(f"{tug['loc']}_{task_id}", 0.0)
            arrival = tug['time'] + travel_time
            start_time = max(arrival, task_tw_lower[t_idx])
            
            # Constraints: Time Window, Planning Horizon, Fuel
            if start_time > task_tw_upper[t_idx]: continue
            
            finish_time = start_time + task_durations[t_idx]
            to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + to_depot > planning_horizon: continue
            
            fuel_req = (travel_time + to_depot) * tug_beta[tug['id']] * tug['hp'] + \
                       task_durations[t_idx] * tug_alpha[tug['id']] * tug['hp']
            
            # Fuel check with safety buffer
            if fuel_req > tug['fuel_rem'] * 0.98: continue
            
            # Scoring this specific tug for this task
            idle_time = max(0, task_tw_lower[t_idx] - arrival)
            # HP Protection: Penalize using high-HP tugs for low-HP tasks
            hp_waste_penalty = 0
            if tug['hp'] > median_tug_hp and req_hp < avg_task_hp:
                hp_waste_penalty = (tug['hp'] - req_hp) * 0.5
            
            st_gap = travel_time + (idle_time * 0.3) + hp_waste_penalty
            
            feasible_tugs_for_task.append({
                'id': tug['id'],
                'score': st_gap,
                'arrival': arrival,
                'hp': tug['hp']
            })
            
        if not feasible_tugs_for_task:
            continue
            
        # Sort tugs by their individual efficiency for this task
        feasible_tugs_for_task.sort(key=lambda x: x['score'])
        
        # Form the best combination for this task
        selected_ids = []
        combo_hp = 0.0
        max_arrival = 0.0
        total_st_score = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_ids.append(ft['id'])
            combo_hp += ft['hp']
            max_arrival = max(max_arrival, ft['arrival'])
            total_st_score += ft['score']
            if combo_hp >= req_hp: break
            if len(selected_ids) >= max_t: break
            
        if combo_hp >= req_hp:
            final_start = max(max_arrival, task_tw_lower[t_idx])
            # Regret calculation: How much worse is the next best tug?
            # If we only have exactly enough tugs, regret is high.
            regret = 0
            if len(feasible_tugs_for_task) > len(selected_ids):
                next_tug = feasible_tugs_for_task[len(selected_ids)]
                regret = next_tug['score'] - feasible_tugs_for_task[0]['score']
            
            # Geographic Reach: Does this task end near other unassigned tasks?
            reach_score = 0
            for other_tid in unassigned_tasks:
                if other_tid == task_id: continue
                dist = time_matrix.get(f"{task_id}_{other_tid}", 5.0)
                reach_score += 1.0 / (dist + 0.5)
            
            # Task priority: Lower score is better
            # We want high regret (urgent), high reach (flexibility), and low ST gap (efficiency)
            priority_score = (total_st_score / len(selected_ids)) - (regret * 0.5) - (reach_score * 0.2)
            
            task_candidates.append({
                'tugs': selected_ids,
                'tid': task_id,
                'start': final_start,
                'priority': priority_score
            })

    if not task_candidates:
        return None, algorithm_data

    # 4. Select the best task based on priority score
    task_candidates.sort(key=lambda x: x['priority'])
    best = task_candidates[0]
    
    # 5. Return Operator
    return AppendTaskOperator(
        tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
        task_id=best['tid'],
        start_time=best['start']
    ), algorithm_data