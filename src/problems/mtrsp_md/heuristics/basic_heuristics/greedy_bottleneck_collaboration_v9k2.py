import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaboration_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Instance #35 Specialized Heuristic: Bottleneck-First Greedy with Collaborative Assignment.
    
    This heuristic addresses the low differentiation in Instance 35 by focusing on 
    tasks with the tightest time windows and highest horsepower requirements, 
    forming collaborative tugboat groups based on proximity and fuel efficiency.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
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

    # 3. Rank tasks by "Tightness-Power" index
    # Priorities: Earlier deadlines and higher horsepower needs
    def task_priority(t_id):
        idx = t_id - 1
        window_width = tw_upper[idx] - tw_lower[idx]
        # Lower score = higher priority
        return (tw_upper[idx], window_width, -task_min_hp[idx])

    uncompleted_tasks.sort(key=task_priority)

    # 4. Track tugboat status (location and time)
    # Location: task_id if at task exit, base_id if at base
    tug_current_time = [0.0] * num_tugboats
    tug_current_loc = [0] * num_tugboats
    tug_fuel_used = [0.0] * num_tugboats

    for t_idx in range(num_tugboats):
        route = current_sol.routes[t_idx]
        base_id = tug_base_map[t_idx]
        if not route:
            tug_current_loc[t_idx] = base_id
            tug_current_time[t_idx] = 0.0
        else:
            last_task = route[-1]
            tug_current_loc[t_idx] = last_task
            tug_current_time[t_idx] = current_sol.task_start_times[last_task] + service_time[last_task-1]
            # Approximate fuel used (simplified for heuristic logic)
            # In a full metaheuristic, we'd use the solution's actual fuel calculation
    
    # 5. Try to assign the best task
    for task_id in uncompleted_tasks:
        t_idx_in_list = task_id - 1
        min_hp_needed = task_min_hp[t_idx_in_list]
        max_vessels = task_max_tugs[t_idx_in_list]
        
        # Find candidates for this task
        candidates = []
        for k in range(num_tugboats):
            # Calculate travel time from current location to task entrance
            loc_from = tug_current_loc[k]
            key = f"{loc_from}_{task_id}"
            travel_time = time_matrix.get(key, 1e6)
            
            arrival_time = tug_current_time[k] + travel_time
            earliest_start = max(arrival_time, tw_lower[t_idx_in_list])
            
            if earliest_start <= tw_upper[t_idx_in_list]:
                # Calculate fuel cost for this leg
                fuel_cost = travel_time * beta[k] * tug_hp[k] + service_time[t_idx_in_list] * alpha[k] * tug_hp[k]
                # Return trip check (approximate)
                return_key = f"{task_id}_{num_tasks + abs(tug_base_map[k])}"
                return_fuel = time_matrix.get(return_key, 0) * beta[k] * tug_hp[k]
                
                if fuel_cost + return_fuel <= fuel_cap[k]:
                    candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'start': earliest_start,
                        'hp': tug_hp[k],
                        'fuel': fuel_cost
                    })
        
        # Sort candidates by arrival time and fuel efficiency
        candidates.sort(key=lambda x: (x['start'], x['fuel']))
        
        # Try to form a group
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start'])
            
            if current_hp >= min_hp_needed:
                if len(selected_tugs) <= max_vessels:
                    # Found a valid group!
                    # Final check: can all tugs start at the same 'latest_arrival'?
                    if latest_arrival <= tw_upper[t_idx_in_list]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=latest_arrival
                        ), algorithm_data
                break
            
            if len(selected_tugs) >= max_vessels:
                break

    # If no task can be appended, return None
    return None, algorithm_data