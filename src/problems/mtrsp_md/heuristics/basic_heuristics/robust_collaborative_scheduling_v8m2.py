import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_scheduling_v8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust scheduling heuristic that prioritizes feasibility by checking 
    full-route validity (including return-to-base) and fuel constraints.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # Helper to calculate fuel used for an existing route
    def get_current_fuel(k_idx):
        route = solution.routes[k_idx]
        b_id = tug_base[k_idx]
        total_fuel = 0.0
        curr_node = b_id
        
        for next_task in route:
            # Transit to task
            key = f"{curr_node}_{next_task}"
            t_travel = time_matrix.get(key, 9999)
            total_fuel += t_travel * beta[k_idx] * tug_hp[k_idx]
            # Service at task
            total_fuel += task_duration[next_task-1] * alpha[k_idx] * tug_hp[k_idx]
            curr_node = next_task
        return total_fuel, curr_node

    # 2. Task Selection Strategy: Tightest Window and HP Demand
    def task_priority(t_id):
        idx = t_id - 1
        return (task_tw_upper[idx], -task_min_hp[idx])

    uncompleted.sort(key=task_priority)

    # 3. Base Dispatch Tracking (to respect delta_b)
    base_usage = {}
    for k in range(num_tugboats):
        if solution.routes[k]:
            b_id = tug_base[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 4. Search for feasible task assignment
    for task_id in uncompleted:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_v = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            b_id = tug_base[k]
            # Check base capacity if this is the tugboat's first task
            if not solution.routes[k]:
                if base_usage.get(b_id, 0) >= base_cap[abs(b_id)-1]:
                    continue
            
            curr_fuel, last_node = get_current_fuel(k)
            
            # Time calculation
            if not solution.routes[k]:
                curr_time = 0.0
            else:
                curr_time = solution.task_start_times[last_node] + task_duration[last_node-1]
            
            travel_key = f"{last_node}_{task_id}"
            t_travel = time_matrix.get(travel_key, 9999)
            arrival = curr_time + t_travel
            
            if arrival <= task_tw_upper[t_idx]:
                # FEASIBILITY LOOK-AHEAD: Can we return to base after this task?
                # Destination node for base b is num_tasks + abs(b)
                dest_node = num_tasks + abs(b_id)
                back_key = f"{task_id}_{dest_node}"
                t_back = time_matrix.get(back_key, 9999)
                
                start_time_est = max(arrival, task_tw_lower[t_idx])
                finish_time_est = start_time_est + task_duration[t_idx]
                return_time = finish_time_est + t_back
                
                if return_time <= planning_horizon:
                    # Fuel look-ahead
                    fuel_to_task = t_travel * beta[k] * tug_hp[k]
                    fuel_service = task_duration[t_idx] * alpha[k] * tug_hp[k]
                    fuel_back = t_back * beta[k] * tug_hp[k]
                    
                    if curr_fuel + fuel_to_task + fuel_service + fuel_back <= fuel_cap[k]:
                        candidates.append({
                            'id': k,
                            'arrival': arrival,
                            'hp': tug_hp[k]
                        })
        
        # Sort candidates: prioritize those who arrive earlier to minimize idle time
        candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_v:
                    # Valid assignment found
                    final_start = max(latest_arrival, task_tw_lower[t_idx])
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=final_start
                    ), algorithm_data
                else:
                    # HP requirement met but vessel limit exceeded
                    break

    return None, algorithm_data