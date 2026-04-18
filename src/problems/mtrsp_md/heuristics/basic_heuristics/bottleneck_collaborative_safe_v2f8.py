import math
from typing import List, Dict, Union, Tuple

def bottleneck_collaborative_safe_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Greedy Heuristic with strict feasibility checks for Fuel, Base Capacity, and Time.
    """
    # 1. Extract instance data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tg_hp = problem_state['tugboat_horsepower']
    tg_fuel_cap = problem_state['tugboat_fuel_capacity']
    tg_alpha = problem_state['tugboat_alpha']
    tg_beta = problem_state['tugboat_beta']
    tg_base = problem_state['tugboat_base_assignment'] 
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # 2. Pre-calculate Base Usage for C7/C8 constraints
    # Base indices in input are -1, -2... map them to 0, 1... for base_capacity list
    base_usage = [0] * num_bases
    for k in range(num_tugboats):
        if solution.routes[k]:
            b_idx = abs(tg_base[k]) - 1
            base_usage[b_idx] += 1

    # 3. Sort tasks by bottleneck score (HP demand and Window tightness)
    def get_bottleneck_score(t_id):
        idx = t_id - 1
        window = max(0.1, tw_upper[idx] - tw_lower[idx])
        return task_min_hp[idx] / window

    uncompleted.sort(key=get_bottleneck_score, reverse=True)

    # 4. Try to find a feasible insertion
    for task_id in uncompleted:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        candidates = []
        for k in range(num_tugboats):
            b_id = tg_base[k]
            b_idx = abs(b_id) - 1
            route = solution.routes[k]
            
            # Check Base Capacity if this is a new departure
            if not route and base_usage[b_idx] >= base_capacity[b_idx]:
                continue
                
            # Track current fuel and time
            curr_fuel = 0.0
            curr_time = 0.0
            curr_node = b_id
            
            # Reconstruct current route's consumption
            prev_node = b_id
            for r_task in route:
                r_idx = r_task - 1
                # Travel to task
                t_travel = time_matrix.get(f"{prev_node}_{r_task}", 1e6)
                curr_fuel += t_travel * tg_beta[k] * tg_hp[k]
                # Service
                curr_fuel += service_time[r_idx] * tg_alpha[k] * tg_hp[k]
                curr_time = solution.task_start_times[r_task] + service_time[r_idx]
                prev_node = r_task
            
            if not route:
                curr_time = 0.0
            
            # Simulate movement to new task
            travel_to_task = time_matrix.get(f"{prev_node}_{task_id}", 1e6)
            arrival_at_task = curr_time + travel_to_task
            earliest_start = max(arrival_at_task, tw_lower[idx])
            
            # Check Time Window
            if earliest_start > tw_upper[idx]:
                continue
                
            # Check Fuel and Horizon (including return to base)
            fuel_to_task = travel_to_task * tg_beta[k] * tg_hp[k]
            fuel_service = service_time[idx] * tg_alpha[k] * tg_hp[k]
            dest_node = num_tasks + abs(b_id)
            travel_to_base = time_matrix.get(f"{task_id}_{dest_node}", 1e6)
            fuel_to_base = travel_to_base * tg_beta[k] * tg_hp[k]
            
            total_fuel_needed = curr_fuel + fuel_to_task + fuel_service + fuel_to_base
            total_time_needed = earliest_start + service_time[idx] + travel_to_base
            
            if total_fuel_needed <= tg_fuel_cap[k] and total_time_needed <= planning_horizon:
                candidates.append({
                    'id': k,
                    'earliest_start': earliest_start,
                    'hp': tg_hp[k],
                    'fuel_at_start': curr_fuel + fuel_to_task
                })
        
        # Sort candidates by arrival time
        candidates.sort(key=lambda x: x['earliest_start'])
        
        # Team formation
        selected_tugs = []
        current_hp = 0.0
        team_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            team_start_time = max(team_start_time, cand['earliest_start'])
            
            if current_hp >= req_hp:
                # Validate the team_start_time against ALL team members' constraints
                # because pushing the start time forward consumes more time/horizon
                is_team_feasible = True
                if team_start_time > tw_upper[idx]:
                    is_team_feasible = False
                else:
                    for t_id in selected_tugs:
                        b_id = tg_base[t_id]
                        dest_node = num_tasks + abs(b_id)
                        t_to_base = time_matrix.get(f"{task_id}_{dest_node}", 1e6)
                        if team_start_time + service_time[idx] + t_to_base > planning_horizon:
                            is_team_feasible = False
                            break
                
                if is_team_feasible and len(selected_tugs) <= max_vessels:
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=team_start_time
                    ), algorithm_data
                elif len(selected_tugs) >= max_vessels:
                    break # Cannot add more tugs to this task

    return None, algorithm_data