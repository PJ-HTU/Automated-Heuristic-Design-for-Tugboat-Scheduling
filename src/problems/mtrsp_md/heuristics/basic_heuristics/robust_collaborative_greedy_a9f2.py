import random
from typing import List, Dict, Union, Tuple

def robust_collaborative_greedy_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust collaborative greedy heuristic that fixes feasibility issues by 
    validating base capacity, fuel limits, and return-to-base timing.
    """
    
    # 1. Extract Problem Data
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
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # 2. Identify Uncompleted Tasks and Base Usage
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Pre-calculate base usage (C7: Base Departure Capacity)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k in range(num_tugboats):
        if current_sol.routes[k]:
            base_id = tugboat_base_assignment[k]
            base_usage[base_id] += 1

    # 3. Priority Ranking: Focus on high HP and tight windows
    def calculate_priority(tid):
        idx = tid - 1
        window_width = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        return (task_min_hp[idx] / 1000.0) / window_width

    uncompleted_tasks.sort(key=calculate_priority, reverse=True)

    # 4. Main Search Loop
    for target_task in uncompleted_tasks:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tugboat_base_assignment[k]
            dest_node = num_tasks + abs(base_id)
            
            # C7: Base Capacity Check (if tugboat not already used)
            if not route and base_usage[base_id] >= base_capacity[abs(base_id)-1]:
                continue

            # Calculate current state (location, time, fuel)
            curr_fuel = 0.0
            if not route:
                curr_loc = base_id
                curr_time = 0.0
            else:
                curr_loc = base_id
                # Reconstruct fuel and time from route
                temp_time = 0.0
                prev_node = base_id
                for node in route:
                    # Travel to task
                    trav_key = f"{prev_node}_{node}"
                    t_trav = time_matrix.get(trav_key, 1e6)
                    curr_fuel += t_trav * tugboat_beta[k] * tugboat_hp[k]
                    # Start time of task
                    s_time = current_sol.task_start_times[node]
                    # Service fuel
                    curr_fuel += task_service_time[node-1] * tugboat_alpha[k] * tugboat_hp[k]
                    temp_time = s_time + task_service_time[node-1]
                    prev_node = node
                curr_loc = route[-1]
                curr_time = temp_time

            # Travel to target task
            travel_to_task_key = f"{curr_loc}_{target_task}"
            t_to_task = time_matrix.get(travel_to_task_key, 1e6)
            arrival_at_task = curr_time + t_to_task
            
            # Earliest start considering TW
            earliest_start = max(arrival_at_task, task_tw_lower[t_idx])
            
            # Feasibility Check: Basic Time and Fuel for this task + Return to Base
            if earliest_start <= task_tw_upper[t_idx]:
                # Fuel for travel to task + service
                fuel_task = (t_to_task * tugboat_beta[k] + task_service_time[t_idx] * tugboat_alpha[k]) * tugboat_hp[k]
                
                # Fuel and time for return to base (C4/C11/C14)
                return_key = f"{target_task}_{dest_node}"
                t_return = time_matrix.get(return_key, 1e6)
                fuel_return = t_return * tugboat_beta[k] * tugboat_hp[k]
                
                finish_time = earliest_start + task_service_time[t_idx] + t_return
                total_fuel_needed = curr_fuel + fuel_task + fuel_return
                
                if finish_time <= planning_horizon and total_fuel_needed <= tugboat_fuel_cap[k]:
                    candidates.append({
                        'id': k,
                        'earliest_start': earliest_start,
                        'hp': tugboat_hp[k],
                        'cost': t_to_task + (earliest_start - arrival_at_task)
                    })

        # Try to satisfy HP requirement with available candidates
        candidates.sort(key=lambda x: (x['earliest_start'], x['cost']))
        
        selected_tugs = []
        current_hp = 0.0
        final_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            final_start_time = max(final_start_time, cand['earliest_start'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Final check: Does final_start_time (synced for all) violate TW or RTB?
                    is_feasible = True
                    for tid in selected_tugs:
                        base_id = tugboat_base_assignment[tid]
                        dest_node = num_tasks + abs(base_id)
                        t_ret = time_matrix.get(f"{target_task}_{dest_node}", 1e6)
                        if final_start_time > task_tw_upper[t_idx] or (final_start_time + task_service_time[t_idx] + t_ret) > planning_horizon:
                            is_feasible = False
                            break
                    
                    if is_feasible:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=final_start_time
                        ), algorithm_data
                break # Cannot satisfy HP within max_tugs for this candidate set

    return None, algorithm_data