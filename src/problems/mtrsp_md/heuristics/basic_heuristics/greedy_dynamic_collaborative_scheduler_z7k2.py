import random
from typing import List, Dict, Union, Tuple

def greedy_dynamic_collaborative_scheduler_z7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for Multi-Base Tugboat Routing and Scheduling.
    Strategy: Dynamic Collaborative Scheduling (DCS)
    - Prioritizes tasks by their earliest start time and minimum horsepower requirements.
    - Dynamically assembles the smallest set of tugboats (balancing base departure capacities) 
      to satisfy horsepower constraints.
    - Specifically handles "collaborative" tasks by evaluating all available tugboats 
      simultaneously rather than one by one.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Sort tasks by a combination of tightness and horsepower demand (Priority Score)
    # Tasks with early tight windows and high HP demand are prioritized
    def task_priority(t_idx):
        idx = t_idx - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        return (task_tw_lower[idx], window_width, -task_min_hp[idx])

    uncompleted_tasks.sort(key=task_priority)

    # 4. Track tugboat status (location and time available)
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [tug_base_map[k] for k in range(num_tugboats)] # Negative values for bases
    tugboat_fuel_used = [0.0] * num_tugboats
    
    # Calculate current usage based on existing solution
    base_departure_counts = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    
    for k, route in enumerate(current_sol.routes):
        home_base = tug_base_map[k]
        if not route:
            continue
        
        base_departure_counts[home_base] += 1
        # Calculate time and fuel consumed for the current route
        curr_loc = home_base
        curr_time = 0.0
        
        for task_id in route:
            # Transit to task
            travel_key = f"{curr_loc}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1000.0)
            
            # Start time at task
            start_time = max(curr_time + travel_time, task_tw_lower[task_id-1])
            
            # Update fuel (transit)
            tugboat_fuel_used[k] += beta[k] * tug_hp[k] * travel_time
            # Update fuel (service)
            tugboat_fuel_used[k] += alpha[k] * tug_hp[k] * task_service_time[task_id-1]
            
            curr_time = start_time + task_service_time[task_id-1]
            curr_loc = task_id
            
        tugboat_times[k] = curr_time
        tugboat_locs[k] = curr_loc

    # 5. Try to find a feasible assignment for the best uncompleted task
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        candidate_tugs = []
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            
            # If boat not yet used, check base capacity
            if not current_sol.routes[k]:
                if base_departure_counts[home_base] >= base_cap[abs(home_base)-1]:
                    continue
            
            # Calculate arrival time
            travel_key = f"{tugboat_locs[k]}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1000.0)
            arrival_time = tugboat_times[k] + travel_time
            
            # Check time window
            if arrival_time <= task_tw_upper[idx]:
                start_time = max(arrival_time, task_tw_lower[idx])
                
                # Preliminary fuel check
                transit_fuel = beta[k] * tug_hp[k] * travel_time
                service_fuel = alpha[k] * tug_hp[k] * task_service_time[idx]
                
                # Check return to base fuel
                return_key = f"{task_id}_{num_tasks + abs(home_base)}"
                return_time = time_matrix.get(return_key, 1000.0)
                return_fuel = beta[k] * tug_hp[k] * return_time
                
                if tugboat_fuel_used[k] + transit_fuel + service_fuel + return_fuel <= fuel_cap[k]:
                    candidate_tugs.append({
                        'id': k,
                        'arrival': arrival_time,
                        'start': start_time,
                        'hp': tug_hp[k],
                        'transit_fuel': transit_fuel
                    })
        
        # If we have candidates, try to pick the best combination
        if candidate_tugs:
            # Sort candidates by arrival time and then by efficiency (HP/fuel)
            candidate_tugs.sort(key=lambda x: (x['start'], -x['hp']))
            
            selected_tugs = []
            current_hp = 0.0
            latest_start = 0.0
            
            for tug in candidate_tugs:
                selected_tugs.append(tug)
                current_hp += tug['hp']
                latest_start = max(latest_start, tug['start'])
                
                if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
                    # Found a valid group!
                    # Verify all can make the latest_start
                    valid_group = True
                    for st in selected_tugs:
                        if latest_start > task_tw_upper[idx]:
                            valid_group = False; break
                    
                    if valid_group:
                        # Success: Create the Operator
                        tugboat_ids = [t['id'] for t in selected_tugs]
                        return AppendTaskOperator(
                            tugboat_ids=tugboat_ids,
                            task_id=task_id,
                            start_time=latest_start
                        ), algorithm_data
                
                if len(selected_tugs) >= max_tugs:
                    break

    return None, algorithm_data