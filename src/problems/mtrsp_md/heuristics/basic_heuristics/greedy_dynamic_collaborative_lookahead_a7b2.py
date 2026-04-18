import random
from typing import List, Dict, Union, Tuple

def greedy_dynamic_collaborative_lookahead_a7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    Strategy: Dynamic Greedy with Collaborative Lookahead.
    Optimizes for instances where task overlap is high and multiple bases must coordinate 
    to meet horsepower requirements for tight-window tasks.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_capacity = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current state of tugboats
    # tug_info[k] = (current_node, current_time, current_fuel)
    tug_info = {}
    for k in range(num_tugboats):
        route = sol.routes[k]
        base_id = tug_base_map[k]
        
        if not route:
            tug_info[k] = (base_id, 0.0, 0.0)
        else:
            last_task = route[-1]
            last_time = sol.task_start_times[last_task]
            duration = task_duration[last_task - 1]
            
            # Calculate fuel spent so far
            fuel = 0.0
            prev_node = base_id
            for task in route:
                # Travel to task
                travel_time = time_matrix.get(f"{prev_node}_{task}", 0.0)
                fuel += travel_time * beta[k] * tug_hp[k]
                # Service
                fuel += task_duration[task-1] * alpha[k] * tug_hp[k]
                prev_node = task
            
            tug_info[k] = (last_task, last_time + duration, fuel)

    # 4. Rank uncompleted tasks by "Urgency" and "Difficulty"
    # Priority = Earliest Start Time + (Duration / Required HP)
    scored_tasks = []
    for t_idx in uncompleted_tasks:
        t_id = t_idx + 1
        # Tightness of window
        urgency = task_tw_lower[t_idx] 
        # Resource intensity
        intensity = task_min_hp[t_idx] / sum(tug_hp)
        scored_tasks.append((t_id, urgency, intensity))
    
    # Sort primarily by earlist start time
    scored_tasks.sort(key=lambda x: (x[1], x[2]))

    # 5. Try to find a feasible assignment for the most urgent task
    for task_id, _, _ in scored_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Find candidates for this task
        candidates = []
        for k in range(num_tugboats):
            curr_node, curr_time, curr_fuel = tug_info[k]
            
            # Travel time to new task
            travel_key = f"{curr_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            # Check feasibility
            if start_time <= task_tw_upper[t_idx]:
                # Check fuel for this leg
                fuel_needed = (travel_time * beta[k] * tug_hp[k]) + (task_duration[t_idx] * alpha[k] * tug_hp[k])
                
                # Check return to base fuel
                base_id = tug_base_map[k]
                return_node = num_tasks + abs(base_id)
                return_travel = time_matrix.get(f"{task_id}_{return_node}", 0.0)
                fuel_to_return = return_travel * beta[k] * tug_hp[k]
                
                if curr_fuel + fuel_needed + fuel_to_return <= fuel_capacity[k]:
                    # Score candidate: (earliest_start, fuel_efficiency)
                    candidates.append({
                        'id': k,
                        'start': start_time,
                        'hp': tug_hp[k],
                        'fuel_inc': fuel_needed
                    })
        
        # Determine if we can satisfy HP requirement
        if not candidates:
            continue
            
        # Sort candidates by earliest start time, then fuel efficiency
        candidates.sort(key=lambda x: (x['start'], x['fuel_inc']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start'])
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # If requirements met, create operator
        if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
            # Ensure all tugboats can actually start at the latest_start
            feasible_all = True
            for k_id in selected_tugs:
                curr_node, curr_time, _ = tug_info[k_id]
                if curr_time + time_matrix.get(f"{curr_node}_{task_id}", 0.0) > latest_start:
                    feasible_all = False
                    break
            
            if feasible_all and latest_start <= task_tw_upper[t_idx]:
                from .operators import AppendTaskOperator
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_start
                )
                return op, algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data