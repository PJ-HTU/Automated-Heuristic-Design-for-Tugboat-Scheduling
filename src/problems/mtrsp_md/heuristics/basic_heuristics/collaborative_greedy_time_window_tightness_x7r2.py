import random
import math
from typing import List, Dict, Union, Tuple

def collaborative_greedy_time_window_tightness_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on Task Overlap Density and Time Window Tightness by prioritizing tasks 
    with the smallest 'latest start time' and high horsepower requirements.
    It uses a collaborative assignment strategy to pack tasks efficiently.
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
    
    # 2. Identify uncompleted tasks (1-indexed)
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Specialized Sorting: Earliest Deadline (Latest Start) + Horsepower Demand
    # Instance #35 characteristics suggest high overlap; we need to clear urgent tasks first.
    uncompleted_tasks.sort(key=lambda x: (task_tw_upper[x-1], -task_min_hp[x-1]))

    # 4. Helper to get current status of tugboats
    def get_tugboat_status(sol):
        status = []
        for k in range(num_tugboats):
            route = sol.routes[k]
            base_id = sol.tugboat_base_assignment[k]
            if not route:
                curr_node = base_id # Negative index
                curr_time = 0.0
                curr_fuel = 0.0
            else:
                curr_node = route[-1] # Task ID (Positive)
                curr_time = sol.task_start_times[curr_node] + task_duration[curr_node-1]
                # Simplified fuel check for heuristic selection
                curr_fuel = 0.0 # Heuristic will validate via logic later
            status.append({'id': k, 'node': curr_node, 'time': curr_time, 'base': base_id})
        return status

    tug_status = get_tugboat_status(current_sol)

    # 5. Try to find a feasible assignment for the best candidate task
    for task_id in uncompleted_tasks:
        required_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        a_s = task_tw_lower[task_id-1]
        b_s = task_tw_upper[task_id-1]
        
        # Find tugboats that can reach this task within its time window
        candidates = []
        for k_stat in tug_status:
            k = k_stat['id']
            # Travel time from current node to task start
            key = f"{k_stat['node']}_{task_id}"
            travel_time = time_matrix.get(key, 1e6)
            
            arrival_time = k_stat['time'] + travel_time
            earliest_start = max(a_s, arrival_time)
            
            if earliest_start <= b_s:
                # Calculate approximate fuel consumption to reach and serve
                # Fuel = (Travel to) + (Service) + (Estimated return to base)
                # We use a conservative estimate for return
                base_node_end = num_tasks + abs(k_stat['base'])
                return_key = f"{task_id}_{base_node_end}"
                return_time = time_matrix.get(return_key, 0.0)
                
                service_fuel = alpha[k] * tug_hp[k] * task_duration[task_id-1]
                travel_fuel = beta[k] * tug_hp[k] * (travel_time + return_time)
                
                if service_fuel + travel_fuel < fuel_cap[k] * 0.95: # 5% safety margin
                    candidates.append({
                        'id': k,
                        'arrival': earliest_start,
                        'hp': tug_hp[k]
                    })
        
        # Sort candidates by arrival time to minimize idle time
        candidates.sort(key=lambda x: x['arrival'])
        
        # Greedily pick tugboats until HP requirement met
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_arrival = max(max_arrival, cand['arrival'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_tugs:
                    # Found a valid group!
                    # Final check: can the last tug still start before b_s?
                    final_start = max(a_s, max_arrival)
                    if final_start <= b_s:
                        from .mtrsp_md_solution import AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=final_start
                        ), algorithm_data
                break # Move to next task if this one failed tug count limit
                
    # If no task can be appended, return None
    return None, algorithm_data