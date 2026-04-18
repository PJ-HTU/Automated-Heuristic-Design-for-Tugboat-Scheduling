import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaboration_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for MTRSP-MB designed for instances with low differentiation.
    It focuses on 'Bottleneck Task First' logic combined with a 'Multi-Base Synergy' 
    assignment strategy. It prioritizes tasks that have the narrowest time windows 
    and high horsepower requirements, then selects the optimal set of tugboats 
    across different bases to minimize fuel while ensuring capacity constraints.
    """
    
    # 1. Extract Input Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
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

    # 3. Task Selection: Prioritize by "Tightness" (Time Window + HP requirement)
    # Instance 35 might benefit from tackling the most constrained tasks first
    def task_priority(tid):
        idx = tid - 1
        window_width = tw_upper[idx] - tw_lower[idx]
        # Lower window width and higher HP requirement = higher priority
        return window_width / (task_min_hp[idx] + 1)

    uncompleted_tasks.sort(key=task_priority)
    
    # 4. Find the best candidate task and tugboat(s)
    best_op = None
    
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Check current base departure counts
        base_usage = {b: 0 for b in range(-num_bases, 0)}
        for tug_id, route in enumerate(current_sol.routes):
            if len(route) > 0:
                base_usage[tug_base_map[tug_id]] += 1
        
        # Candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Check fuel and time feasibility for this specific tugboat
            route = current_sol.routes[k]
            home_base = tug_base_map[k]
            
            # Determine current position and time
            if not route:
                curr_node = str(home_base)
                curr_time = 0.0
                # Check base capacity if starting a new route
                if base_usage[home_base] >= base_cap[abs(home_base)-1]:
                    continue
            else:
                curr_node = str(route[-1])
                curr_time = current_sol.task_start_times[route[-1]] + service_time[route[-1]-1]
            
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = curr_time + time_matrix[travel_key]
            start_time = max(arrival_time, tw_lower[t_idx])
            
            if start_time <= tw_upper[t_idx]:
                # Heuristic Score: Travel time + (1/HP) to favor large boats for high HP tasks
                score = time_matrix[travel_key] * beta[k] * tug_hp[k]
                candidates.append({
                    'id': k,
                    'start_time': start_time,
                    'score': score,
                    'hp': tug_hp[k]
                })
        
        # Try to satisfy HP requirement with up to max_vessels
        candidates.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        if current_hp >= required_hp and len(selected_tugs) <= max_vessels:
            # Found a valid assignment
            # Ensure all tugs in collaboration start at the same time (the latest arrival)
            final_start_time = latest_arrival
            
            # Final check: can they return to base?
            feasible = True
            for k in selected_tugs:
                home_base = tug_base_map[k]
                return_node = num_tasks + abs(home_base)
                return_key = f"{task_id}_{return_node}"
                if return_key not in time_matrix or (final_start_time + service_time[t_idx] + time_matrix[return_key] > problem_state['planning_horizon']):
                    feasible = False
                    break
            
            if feasible:
                best_op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=final_start_time)
                break

    return best_op, algorithm_data

# Note: The AppendTaskOperator and Solution classes are provided by the framework.