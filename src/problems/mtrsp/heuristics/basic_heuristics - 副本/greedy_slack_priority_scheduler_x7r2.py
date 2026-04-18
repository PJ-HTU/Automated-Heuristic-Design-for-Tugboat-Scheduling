from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_slack_priority_scheduler_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    Instance #31 analysis shows a need for high differentiation. This heuristic focuses on 
    'Slack-to-Horsepower' efficiency. It prioritizes tasks that are tight in time windows 
    but have high horsepower requirements by matching them with the smallest feasible 
    set of tugboats to preserve high-power assets for later heavy tasks.
    """
    
    # 1. Extract helper functions and state
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    
    # 2. Identify candidate tasks based on Slack-Horsepower Ratio
    # We want to serve tasks that are about to expire or have high requirements
    task_scores = []
    current_time_ref = max([get_tugboat_state(k)['current_time'] for k in range(num_tugboats)]) if num_tugboats > 0 else 0
    
    for tid in unassigned_tasks:
        idx = tid - 1
        slack = task_tw_upper[idx] - current_time_ref
        hp_req = task_min_hp[idx]
        # Priority Score: Low slack and high HP requirement get higher priority
        # We add a small epsilon to slack to avoid division by zero
        score = hp_req / (max(0.1, slack))
        task_scores.append((tid, score))
    
    # Sort tasks by priority score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 3. Try to schedule the best task
    for tid, _ in task_scores:
        idx = tid - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Get availability for all tugboats for this specific task
        tugboat_candidates = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, tid)
            # Earliest start is max of arrival and TW lower bound
            start_time = max(arrival_time, task_tw_lower[idx])
            
            # Check feasibility: Time Window and Planning Horizon
            if start_time <= task_tw_upper[idx] and (start_time + task_service_time[idx]) <= problem_state['planning_horizon']:
                # Check Fuel (Simplified check: current + estimated transit/service)
                # Fuel check is handled more robustly by the simulation, but we filter here
                current_fuel = get_tugboat_fuel_used(k)
                if current_fuel < tugboat_fuel_cap[k] * 0.95: # Safety margin
                    tugboat_candidates.append({
                        'id': k,
                        'hp': tugboat_hp[k],
                        'start_time': start_time,
                        'efficiency': tugboat_hp[k] / (start_time + 0.1) # Prefer high HP available early
                    })
        
        if not tugboat_candidates:
            continue
            
        # 4. Collaborative Assignment Logic
        # Sort candidates by HP descending to meet requirements with fewest boats
        tugboat_candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        selected_tugs = []
        accumulated_hp = 0.0
        latest_start = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if accumulated_hp >= min_hp_needed:
                break
        
        # Validate if constraints met
        if accumulated_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
            # Final check on latest_start vs TW upper
            if latest_start <= task_tw_upper[idx]:
                operator = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=tid,
                    start_time=latest_start
                )
                return operator, algorithm_data

    return None, algorithm_data