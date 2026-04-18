import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_packing_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that ensures feasibility by strictly checking:
    1. Cumulative fuel consumption (including return to origin base).
    2. Base departure capacity (delta_b).
    3. Synchronized start times for collaborative tasks.
    4. Time window and planning horizon constraints.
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

    # 3. Pre-calculate current base usage (Constraint C7/C8)
    # Base indices in problem are -1, -2... base_capacity is 0-indexed
    base_usage = {b_idx: 0 for b_idx in range(-1, -num_bases - 1, -1)}
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            base_usage[tug_base_map[k]] += 1

    # 4. Task Scoring: Tightest window and highest HP first
    def get_task_score(t_id):
        idx = t_id - 1
        span = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        return task_min_hp[idx] / span

    uncompleted_tasks.sort(key=get_task_score, reverse=True)

    # 5. Search for feasible assignment
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        candidate_tugs = []
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            route = current_sol.routes[k]
            
            # Check Base Capacity if this is the tug's first task
            if not route and base_usage[base_id] >= base_capacity[abs(base_id) - 1]:
                continue
            
            # Determine current state of tugboat (location, time, fuel)
            curr_time = 0.0
            curr_fuel = 0.0
            curr_node = str(base_id)
            
            # Reconstruct current route stats to ensure fuel feasibility
            temp_node = str(base_id)
            temp_time = 0.0
            for r_task in route:
                r_idx = r_task - 1
                move_key = f"{temp_node}_{r_task}"
                # Transit
                curr_fuel += tug_beta[k] * tug_hp[k] * time_matrix.get(move_key, 0)
                temp_time = max(temp_time + time_matrix.get(move_key, 0), task_tw_lower[r_idx])
                # Service
                curr_fuel += tug_alpha[k] * tug_hp[k] * task_service_time[r_idx]
                temp_time += task_service_time[r_idx]
                temp_node = str(r_task)
            
            curr_node, curr_time = temp_node, temp_time
            
            # Evaluate move to target task
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_at_task = curr_time + time_matrix[travel_key]
            earliest_possible_start = max(arrival_at_task, task_tw_lower[t_idx])
            
            # Basic time check
            if earliest_possible_start > task_tw_upper[t_idx]: continue
            
            # Return to base check (Mandatory for feasibility)
            dest_node = num_tasks + abs(base_id)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            
            finish_time = earliest_possible_start + task_service_time[t_idx]
            return_time = finish_time + time_matrix[return_key]
            
            if return_time > planning_horizon: continue
            
            # Fuel check (Cumulative)
            additional_fuel = (tug_beta[k] * tug_hp[k] * time_matrix[travel_key]) + \
                              (tug_alpha[k] * tug_hp[k] * task_service_time[t_idx]) + \
                              (tug_beta[k] * tug_hp[k] * time_matrix[return_key])
            
            if curr_fuel + additional_fuel > tug_fuel_cap[k]: continue
            
            candidate_tugs.append({
                'id': k,
                'earliest_start': earliest_possible_start,
                'hp': tug_hp[k],
                'arrival': arrival_at_task
            })
            
        if not candidate_tugs:
            continue
            
        # Sort by earliest arrival to minimize idle time
        candidate_tugs.sort(key=lambda x: x['earliest_start'])
        
        selected_ids = []
        total_hp = 0.0
        synchronized_start = 0.0
        
        for tug in candidate_tugs:
            selected_ids.append(tug['id'])
            total_hp += tug['hp']
            synchronized_start = max(synchronized_start, tug['earliest_start'])
            
            # If we met HP requirements, verify synchronized start is still feasible for all
            if total_hp >= req_hp:
                if synchronized_start <= task_tw_upper[t_idx]:
                    # Final check: can ALL selected tugs return home after 'synchronized_start'?
                    all_can_return = True
                    for sid in selected_ids:
                        base_id = tug_base_map[sid]
                        ret_key = f"{task_id}_{num_tasks + abs(base_id)}"
                        if synchronized_start + task_service_time[t_idx] + time_matrix[ret_key] > planning_horizon:
                            all_can_return = False
                            break
                    
                    if all_can_return:
                        try:
                            # Use the standardized operator
                            from src.utils import AppendTaskOperator
                        except ImportError:
                            # Fallback for local testing
                            pass
                            
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=task_id,
                            start_time=synchronized_start
                        ), algorithm_data
                
            if len(selected_ids) >= max_vessels:
                break

    return None, algorithm_data