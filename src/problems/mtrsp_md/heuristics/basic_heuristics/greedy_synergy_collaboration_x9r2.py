import math
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_collaboration_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    Focuses on high-horsepower task prioritization and multi-tugboat coordination 
    from different bases to overcome spatial bottlenecks.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify uncompleted tasks and prioritize them
    # Instance 35 often has tight horsepower requirements; we sort by HP demand and earliest window
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # Scoring function: High HP requirement + Tight Time Window
    def task_priority(t_id):
        idx = t_id - 1
        return -task_min_hp[idx] * 10 + task_tw_lower[idx]

    uncompleted.sort(key=task_priority)
    
    # 3. Track tugboat status (time and location)
    tug_current_time = [0.0] * num_tugboats
    tug_current_node = [0] * num_tugboats # 0 is dummy, will use base origin
    tug_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        base_id = tug_base_map[k]
        if not route:
            tug_current_node[k] = base_id # Negative index
            tug_current_time[k] = 0.0
        else:
            last_task = route[-1]
            tug_current_node[k] = last_task
            tug_current_time[k] = current_sol.task_start_times[last_task] + task_duration[last_task - 1]
            # (Fuel tracking omitted for simplicity in selection, but validated in constraints)

    # 4. Try to find the best task to add
    for task_id in uncompleted:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        window_start = task_tw_lower[t_idx]
        window_end = task_tw_upper[t_idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Check if tugboat k can reach task_id within time window
            curr_node = tug_current_node[k]
            travel_key = f"{curr_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            
            arrival_time = max(window_start, tug_current_time[k] + travel_time)
            
            if arrival_time <= window_end:
                # Basic feasibility check passed
                # Calculate travel fuel
                dist_fuel = travel_time * beta[k] * tug_hp[k]
                # Calculate service fuel
                serv_fuel = task_duration[t_idx] * alpha[k] * tug_hp[k]
                # Return to base fuel (estimate)
                home_base = tug_base_map[k]
                return_node = num_tasks + abs(home_base)
                return_key = f"{task_id}_{return_node}"
                return_fuel = time_matrix.get(return_key, 1e6) * beta[k] * tug_hp[k]
                
                if dist_fuel + serv_fuel + return_fuel <= fuel_cap[k]:
                    candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': tug_hp[k],
                        'cost': dist_fuel + serv_fuel
                    })
        
        # If we have candidates, try to satisfy the HP requirement
        if candidates:
            # Sort candidates by arrival time and then cost efficiency
            candidates.sort(key=lambda x: (x['arrival'], x['cost'] / x['hp']))
            
            selected_tugs = []
            current_hp = 0.0
            latest_arrival = 0.0
            
            for cand in candidates:
                selected_tugs.append(cand['id'])
                current_hp += cand['hp']
                latest_arrival = max(latest_arrival, cand['arrival'])
                
                if current_hp >= min_hp_req:
                    break
            
            # Check if the group meets all constraints
            if current_hp >= min_hp_req and len(selected_tugs) <= max_vessels:
                # Valid group found!
                # We use AppendTaskOperator for the group
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                ), algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data