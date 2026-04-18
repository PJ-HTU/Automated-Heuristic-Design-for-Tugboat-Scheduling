import numpy as np
from typing import List, Dict, Union, Tuple

def robust_collaborative_scheduler_a7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy scheduler that prioritizes feasibility across all constraints,
    including fuel capacity, base capacity, and synchronized collaborative timing.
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
    base_capacity = problem_state['base_capacity']
    
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    planning_horizon = problem_state['planning_horizon']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Base Usage (C7/C8: Base Capacity Constraint)
    # base_id is negative (-1, -2, ...). Use abs(b)-1 for 0-indexing.
    base_usage = [0] * num_bases
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b_idx = abs(tug_base_map[k]) - 1
            base_usage[b_idx] += 1

    # 4. Task Prioritization (Tightest Window First)
    task_priorities = []
    for t_id in uncompleted_tasks:
        slack = task_tw_upper[t_id-1] - task_tw_lower[t_id-1]
        hp_ratio = task_min_hp[t_id-1] / max(tug_hp)
        # Priority score: low slack and high HP requirement
        score = -slack + 2.0 * hp_ratio 
        task_priorities.append((score, t_id))
    
    task_priorities.sort(key=lambda x: x[0], reverse=True)
    
    # 5. Iterative Scheduling
    for _, target_task in task_priorities:
        min_hp_needed = task_min_hp[target_task-1]
        max_tugs_allowed = task_max_tugs[target_task-1]
        
        feasible_tugs_for_task = []
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            b_idx = abs(base_id) - 1
            
            # Constraint: Base Capacity (only if tugboat is not yet used)
            if not route and base_usage[b_idx] >= base_capacity[b_idx]:
                continue
            
            # Calculate current state of tugboat (Time, Position, Fuel)
            curr_fuel = 0.0
            if not route:
                curr_node = str(base_id)
                curr_time = 0.0
            else:
                # Calculate accumulated fuel and time
                prev_node = str(base_id)
                curr_time = 0.0
                for task in route:
                    # Travel to task
                    t_key = f"{prev_node}_{task}"
                    travel_t = time_matrix.get(t_key, 0.0)
                    curr_time = max(curr_time + travel_t, task_tw_lower[task-1])
                    curr_fuel += travel_t * tug_beta[k] * tug_hp[k]
                    # Service
                    curr_fuel += task_service_time[task-1] * tug_alpha[k] * tug_hp[k]
                    curr_time += task_service_time[task-1]
                    prev_node = str(task)
                curr_node = prev_node

            # Check reachability to target task
            travel_key = f"{curr_node}_{target_task}"
            if travel_key not in time_matrix:
                continue
                
            travel_time = time_matrix[travel_key]
            arrival_at_task = max(curr_time + travel_time, task_tw_lower[target_task-1])
            
            # Check Task Time Window
            if arrival_at_task > task_tw_upper[target_task-1]:
                continue
            
            # Check Return to Base (Path: target_task -> end_node)
            end_node = str(num_tasks + abs(base_id))
            return_key = f"{target_task}_{end_node}"
            if return_key not in time_matrix:
                continue
                
            return_travel_time = time_matrix[return_key]
            completion_time = arrival_at_task + task_service_time[target_task-1]
            return_time = completion_time + return_travel_time
            
            # Constraint: Planning Horizon
            if return_time > planning_horizon:
                continue
            
            # Constraint: Fuel Capacity (C14)
            added_fuel = (travel_time * tug_beta[k] * tug_hp[k] + 
                          task_service_time[target_task-1] * tug_alpha[k] * tug_hp[k] +
                          return_travel_time * tug_beta[k] * tug_hp[k])
            
            if curr_fuel + added_fuel <= tug_fuel_cap[k]:
                feasible_tugs_for_task.append({
                    'id': k,
                    'arrival': arrival_at_task,
                    'hp': tug_hp[k]
                })

        # Sort tugboats by earliest arrival to minimize start time
        feasible_tugs_for_task.sort(key=lambda x: x['arrival'])
        
        # 6. Team Selection
        selected_ids = []
        total_hp = 0.0
        required_start_time = 0.0
        
        for tug in feasible_tugs_for_task:
            selected_ids.append(tug['id'])
            total_hp += tug['hp']
            required_start_time = max(required_start_time, tug['arrival'])
            
            # Check if we have enough HP
            if total_hp >= min_hp_needed:
                # Crucial Check: Does the synchronized start time still respect everyone's TW?
                # Since required_start_time is the max of arrivals, we only need to check the task upper bound
                if required_start_time <= task_tw_upper[target_task-1]:
                    if len(selected_ids) <= max_tugs_allowed:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=target_task,
                            start_time=required_start_time
                        ), algorithm_data
                break # If HP met but time failed, this task-combination is impossible
                
    return None, algorithm_data