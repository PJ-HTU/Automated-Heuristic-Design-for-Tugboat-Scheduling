import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_greedy_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic for MTRSP-MB that ensures feasibility across all constraints.
    Fixes include: return-to-base timing, fuel capacity verification, and base capacity limits.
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
    tugboat_base_map = problem_state['tugboat_base_assignment'] # Base index: -1, -2...
    base_capacity = problem_state['base_capacity'] # Index 0 corresponds to Base -1
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify Uncompleted Tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Base Usage (C7/C8)
    base_usage = {b_idx: 0 for b_idx in range(-1, -num_bases - 1, -1)}
    for k_id, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_id = current_sol.tugboat_base_assignment[k_id]
            base_usage[b_id] += 1

    # 4. Helper to check tugboat status accurately
    def get_tugboat_metrics(k_id):
        route = current_sol.routes[k_id]
        b_id = current_sol.tugboat_base_assignment[k_id]
        
        curr_fuel = 0.0
        if not route:
            curr_pos = b_id
            curr_time = 0.0
        else:
            # Reconstruct fuel and time
            curr_pos = b_id
            curr_time = 0.0
            prev_node = b_id
            for t_id in route:
                # Travel to task
                travel_key = f"{prev_node}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                # Service fuel + travel fuel
                curr_fuel += (beta[k_id] * tugboat_hp[k_id] * t_travel)
                curr_time = max(curr_time + t_travel, task_tw_lower[t_id-1])
                curr_fuel += (alpha[k_id] * tugboat_hp[k_id] * task_service_time[t_id-1])
                curr_time += task_service_time[t_id-1]
                prev_node = t_id
            curr_pos = prev_node
            
        return curr_pos, curr_time, curr_fuel

    # 5. Priority Scoring (Tightest Deadline & Heavy HP first)
    task_scores = []
    for t_idx in uncompleted_tasks:
        t_id = t_idx + 1
        # Priority on tasks ending soonest and requiring many resources
        score = task_tw_upper[t_idx] * 0.8 + (1000.0 / (task_min_hp[t_idx] + 1)) * 0.2
        task_scores.append((score, t_id))
    
    task_scores.sort()

    # 6. Search for Feasible Assignment
    for _, task_id in task_scores:
        t_idx = task_id - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            b_id = tugboat_base_map[k]
            # Check base capacity if tugboat is currently unused
            if not current_sol.routes[k] and base_usage[b_id] >= base_capacity[abs(b_id)-1]:
                continue
                
            pos, ready_time, used_fuel = get_tugboat_metrics(k)
            
            # Travel to task
            to_task_key = f"{pos}_{task_id}"
            if to_task_key not in time_matrix: continue
            
            travel_to_time = time_matrix[to_task_key]
            arrival_time = ready_time + travel_to_time
            
            # Feasibility: Time Window
            if arrival_time > task_tw_upper[t_idx]: continue
            
            start_time = max(arrival_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            # Feasibility: Planning Horizon & Return to Base
            dest_node = num_tasks + abs(b_id)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            
            travel_home_time = time_matrix[return_key]
            if end_time + travel_home_time > planning_horizon: continue
            
            # Feasibility: Fuel Capacity (C14)
            fuel_to = beta[k] * tugboat_hp[k] * travel_to_time
            fuel_service = alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            fuel_home = beta[k] * tugboat_hp[k] * travel_home_time
            if used_fuel + fuel_to + fuel_service + fuel_home > fuel_cap[k]: continue
            
            candidates.append({
                'id': k,
                'arrival': arrival_time,
                'hp': tugboat_hp[k],
                'start_time': start_time
            })
            
        # Sort candidates by arrival time to minimize idle time
        candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= min_hp_needed:
                if len(selected_tugs) <= max_tugs:
                    # Final synchronization check: all tugs must start at same time
                    final_start = max(latest_arrival, task_tw_lower[t_idx])
                    
                    # One last check for fuel and time with the synchronized start
                    feasible_team = True
                    for k_id in selected_tugs:
                        # Since final_start >= cand['start_time'], we only need to check horizon
                        if final_start + task_service_time[t_idx] + time_matrix[f"{task_id}_{num_tasks + abs(tugboat_base_map[k_id])}"] > planning_horizon:
                            feasible_team = False
                            break
                    
                    if feasible_team:
                        from AppendTaskOperator_implementation import AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=final_start
                        ), algorithm_data
                break # Cannot satisfy HP with this subset or exceeded max_tugs
                    
    return None, algorithm_data