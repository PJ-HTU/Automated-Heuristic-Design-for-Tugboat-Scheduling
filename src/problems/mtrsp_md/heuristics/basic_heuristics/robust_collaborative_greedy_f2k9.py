import random
from typing import List, Dict, Union, Tuple

def robust_collaborative_greedy_f2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic for MTRSP-MB that ensures feasibility by strictly 
    checking fuel capacity, base dispatch limits, and time windows.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set()
    for route in current_sol.routes:
        for t_id in route:
            completed_tasks.add(t_id)
    
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Pre-calculate Base Usage and Tugboat States
    # Base indices in problem are -1, -2... map to 0, 1... for capacity check
    base_usage = [0] * num_bases
    tug_current_fuel = [0.0] * num_tugboats
    tug_end_times = [0.0] * num_tugboats
    tug_locations = [0] * num_tugboats 

    for k in range(num_tugboats):
        base_id = tug_base_map[k]
        base_idx = abs(base_id) - 1
        route = current_sol.routes[k]
        
        if not route:
            tug_locations[k] = base_id
            tug_end_times[k] = 0.0
            tug_current_fuel[k] = 0.0
        else:
            base_usage[base_idx] += 1
            curr_loc = base_id
            curr_time = 0.0
            curr_fuel = 0.0
            
            for task_id in route:
                # Travel to task
                travel_key = f"{curr_loc}_{task_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += t_travel * tug_beta[k] * tug_hp[k]
                
                # Perform task
                start_t = current_sol.task_start_times[task_id]
                curr_fuel += service_times[task_id-1] * tug_alpha[k] * tug_hp[k]
                
                curr_loc = task_id
                curr_time = start_t + service_times[task_id-1]
            
            tug_locations[k] = curr_loc
            tug_end_times[k] = curr_time
            tug_current_fuel[k] = curr_fuel

    # 4. Priority Sorting (Earliest Deadline First with Slack)
    uncompleted_tasks.sort(key=lambda x: tw_upper[x-1])

    # 5. Search for Feasible Assignment
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            base_idx = abs(base_id) - 1
            
            # Check Base Capacity (if tugboat is starting fresh)
            if not current_sol.routes[k] and base_usage[base_idx] >= base_capacity[base_idx]:
                continue
                
            # Time Feasibility
            travel_key = f"{tug_locations[k]}_{task_id}"
            t_travel = time_matrix.get(travel_key, 1e6)
            arrival = tug_end_times[k] + t_travel
            earliest_k = max(arrival, tw_lower[t_idx])
            
            if earliest_k > tw_upper[t_idx]:
                continue
                
            # Fuel Feasibility (Current + Travel + Service + Return to Base)
            fuel_travel = t_travel * tug_beta[k] * tug_hp[k]
            fuel_service = service_times[t_idx] * tug_alpha[k] * tug_hp[k]
            
            dest_node = num_tasks + abs(base_id)
            return_key = f"{task_id}_{dest_node}"
            t_return = time_matrix.get(return_key, 1e6)
            fuel_return = t_return * tug_beta[k] * tug_hp[k]
            
            total_fuel_needed = tug_current_fuel[k] + fuel_travel + fuel_service + fuel_return
            
            if total_fuel_needed <= tug_fuel_cap[k] and (earliest_k + service_times[t_idx] + t_return) <= planning_horizon:
                candidates.append({
                    'id': k,
                    'earliest_start': earliest_k,
                    'hp': tug_hp[k],
                    'is_new': not current_sol.routes[k]
                })
        
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival to minimize idle time
        candidates.sort(key=lambda x: x['earliest_start'])
        
        team = []
        team_hp = 0.0
        team_start_time = 0.0
        
        for cand in candidates:
            team.append(cand['id'])
            team_hp += cand['hp']
            team_start_time = max(team_start_time, cand['earliest_start'])
            
            if team_hp >= req_hp:
                break
            if len(team) >= max_vessels:
                break
        
        # Final Feasibility Check for the Team
        if team_hp >= req_hp and len(team) <= max_vessels:
            # Check if synchronized start time still fits everyone's window
            if all(team_start_time <= tw_upper[t_idx] for _ in team):
                return AppendTaskOperator(
                    tugboat_ids=team,
                    task_id=task_id,
                    start_time=team_start_time
                ), algorithm_data

    return None, algorithm_data