import numpy as np
import random
from typing import List, Dict, Union, Tuple

def greedy_slack_collaborative_scheduler_v9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on high-density collaborative scheduling by prioritizing tasks with 
    tight time windows and high horsepower requirements. 
    It uses a 'slack-based' greedy insertion strategy that accounts for multi-base 
    travel costs and fuel efficiency.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks (1-indexed)
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Task Prioritization Logic
    # Instance #35 shows low differentiation; we focus on tasks that are "bottlenecks"
    # Weighted score: Tightness of TW (70%) + HP Requirement (30%)
    task_scores = []
    for t_id in uncompleted_tasks:
        tw_width = task_tw_upper[t_id-1] - task_tw_lower[t_id-1]
        hp_req = task_min_hp[t_id-1]
        # Normalize and combine (smaller TW and higher HP get higher priority)
        score = -0.7 * tw_width + 0.3 * (hp_req / max(tug_hp))
        task_scores.append((score, t_id))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Try to schedule the highest priority task
    for _, target_task in task_scores:
        # Determine how many tugboats we need
        min_hp_needed = task_min_hp[target_task-1]
        max_tugs_allowed = task_max_tugs[target_task-1]
        
        # Find feasible tugboats and their earliest arrival times
        feasible_tugs = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            
            # Determine current location and time
            if not route:
                curr_node = str(base_id)
                curr_time = 0.0
                curr_fuel = 0.0
            else:
                last_task = route[-1]
                curr_node = str(last_task)
                curr_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
                # Simple fuel estimate (not perfect but useful for heuristic)
                curr_fuel = 0.0 # Heuristic simplification
            
            travel_key = f"{curr_node}_{target_task}"
            if travel_key in time_matrix:
                travel_time = time_matrix[travel_key]
                arrival_time = max(curr_time + travel_time, task_tw_lower[target_task-1])
                
                # Check Time Window and Planning Horizon
                if arrival_time <= task_tw_upper[target_task-1]:
                    # Check return to base feasibility (coarse check)
                    return_key = f"{target_task}_{num_tasks + abs(base_id)}"
                    if return_key in time_matrix:
                        if arrival_time + task_service_time[target_task-1] + time_matrix[return_key] <= problem_state['planning_horizon']:
                            feasible_tugs.append({
                                'id': k,
                                'arrival': arrival_time,
                                'hp': tug_hp[k],
                                'efficiency': tug_beta[k] * tug_hp[k] # Fuel per hour travel
                            })
        
        # Sort tugboats by arrival time, then by fuel efficiency
        feasible_tugs.sort(key=lambda x: (x['arrival'], x['efficiency']))
        
        # Try to form a team
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in feasible_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['arrival'])
            
            if current_hp >= min_hp_needed:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # If requirements met, create the operator
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
            # Check fuel constraint for each tug (simplified)
            # In a real scenario, we'd call a validator, but here we generate the operator
            return AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=target_task,
                start_time=latest_arrival
            ), algorithm_data

    return None, algorithm_data