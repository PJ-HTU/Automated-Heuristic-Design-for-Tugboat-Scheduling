import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_greedy_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that prioritizes collaborative tasks while 
    strictly enforcing time windows, fuel capacity, base capacity, and 
    the mandatory return-to-base constraint.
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
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    planning_horizon = problem_state['planning_horizon']

    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Pre-calculate Base Usage (C7, C8: Base Capacity)
    base_usage = {} # Base index (negative) -> count
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b_id = tugboat_base_assignment[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 4. Task Scoring (Urgency based on Time Window and HP)
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = max(0.5, task_tw_upper[idx] - task_tw_lower[idx])
        hp_need = task_min_hp[idx]
        # Higher score for high HP and tight windows
        score = (hp_need / 1000.0) / tw_width
        task_scores.append((t_id, score))
    
    task_scores.sort(key=lambda x: x[1], reverse=True)

    # 5. Feasibility-Checked Assignment
    for target_task, _ in task_scores:
        t_idx = target_task - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        potential_tugs = []
        
        for k in range(num_tugboats):
            home_base = tugboat_base_assignment[k]
            base_idx = abs(home_base) - 1 # 0-indexed for base_capacity
            
            # Check Base Capacity if this is the tugboat's first task
            is_first_task = len(current_sol.routes[k]) == 0
            if is_first_task:
                if base_usage.get(home_base, 0) >= base_capacity[base_idx]:
                    continue
            
            # Calculate current state
            route = current_sol.routes[k]
            if not route:
                curr_node = str(home_base)
                curr_time = 0.0
                accumulated_fuel = 0.0
            else:
                curr_node = str(route[-1])
                curr_time = current_sol.task_start_times[route[-1]] + task_service_time[route[-1]-1]
                # Calculate fuel already spent
                accumulated_fuel = 0.0 # Will calculate in simulation below
            
            # Simulate Full Route Feasibility (including return to base)
            travel_key = f"{curr_node}_{target_task}"
            if travel_key not in time_matrix: continue
            
            arrival_at_task = curr_time + time_matrix[travel_key]
            start_service = max(arrival_at_task, task_tw_lower[t_idx])
            end_service = start_service + task_service_time[t_idx]
            
            # Check Time Window and Planning Horizon
            if start_service > task_tw_upper[t_idx] or end_service > planning_horizon:
                continue
                
            # Check Return to Base (C4, C12, C13)
            # Destination node: n - b
            dest_node = num_tasks + abs(home_base)
            return_key = f"{target_task}_{dest_node}"
            if return_key not in time_matrix: continue
            
            arrival_at_base = end_service + time_matrix[return_key]
            if arrival_at_base > planning_horizon:
                continue

            # Check Fuel Capacity (C14)
            # 1. Travel to task
            fuel_needed = time_matrix[travel_key] * tugboat_beta[k] * tugboat_hp[k]
            # 2. Service
            fuel_needed += task_service_time[t_idx] * tugboat_alpha[k] * tugboat_hp[k]
            # 3. Travel back to base
            fuel_needed += time_matrix[return_key] * tugboat_beta[k] * tugboat_hp[k]
            
            # 4. Re-calculate existing route fuel (simplified but safe)
            existing_fuel = 0.0
            temp_node = str(home_base)
            for r_task in route:
                r_idx = r_task - 1
                t_to = f"{temp_node}_{r_task}"
                existing_fuel += time_matrix[t_to] * tugboat_beta[k] * tugboat_hp[k]
                existing_fuel += task_service_time[r_idx] * tugboat_alpha[k] * tugboat_hp[k]
                temp_node = str(r_task)
            
            if (existing_fuel + fuel_needed) > tugboat_fuel_cap[k]:
                continue
                
            potential_tugs.append({
                'id': k,
                'hp': tugboat_hp[k],
                'arrival': start_service
            })

        # Try to satisfy HP requirement
        if not potential_tugs:
            continue
            
        # Sort by HP descending to use fewer tugboats
        potential_tugs.sort(key=lambda x: x['hp'], reverse=True)
        
        selected_ids = []
        sum_hp = 0.0
        max_start = 0.0
        
        for tug in potential_tugs:
            selected_ids.append(tug['id'])
            sum_hp += tug['hp']
            max_start = max(max_start, tug['arrival'])
            
            if sum_hp >= min_hp_req:
                if len(selected_ids) <= max_tugs:
                    # Final check: Can all tugboats start at max_start and still return to base?
                    final_valid = True
                    for s_id in selected_ids:
                        dest_node = num_tasks + abs(tugboat_base_assignment[s_id])
                        ret_key = f"{target_task}_{dest_node}"
                        if (max_start + task_service_time[t_idx] + time_matrix[ret_key]) > planning_horizon:
                            final_valid = False
                            break
                    
                    if final_valid:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=target_task,
                            start_time=max_start
                        ), algorithm_data
                break

    return None, algorithm_data