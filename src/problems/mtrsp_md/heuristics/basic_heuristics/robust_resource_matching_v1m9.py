from src.problems.mtrsp_md.components import *
import math

def robust_resource_matching_v1m9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Matching Heuristic (RRMH) - Version v1m9
    Focuses on strict feasibility verification for Multi-Base constraints.
    """
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Precise Tugboat States
    tug_states = []
    # Base usage is based on how many tugboats have non-empty routes
    base_usage = {abs(b_id): 0 for b_id in range(-num_tasks, 0) if abs(b_id) <= len(base_capacity)}
    
    for k in range(num_tugboats):
        b_id = tugboat_base_assignment[k] # e.g., -1
        b_idx = abs(b_id)
        
        accumulated_fuel = 0.0
        current_time = 0.0
        last_node = str(b_id)
        
        if routes[k]:
            base_usage[b_idx] += 1
            for t_id in routes[k]:
                # Travel to task
                travel_key = f"{last_node}_{t_id}"
                travel_time = time_matrix.get(travel_key, 0.0)
                accumulated_fuel += travel_time * tugboat_beta[k] * tugboat_horsepower[k]
                
                # Service
                s_time = task_start_times[t_id]
                accumulated_fuel += task_service_time[t_id-1] * tugboat_alpha[k] * tugboat_horsepower[k]
                
                current_time = s_time + task_service_time[t_id-1]
                last_node = str(t_id)
        
        tug_states.append({
            'k': k,
            'last_node': last_node,
            'time': current_time,
            'used_fuel': accumulated_fuel,
            'base_id': b_id,
            'hp': tugboat_horsepower[k]
        })

    # 4. Greedy Selection with Strict Feasibility
    # Sort tasks by deadline and then by requirement
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], task_min_horsepower[t-1]))
    
    best_op = None
    best_score = -float('inf')

    for task_id in uncompleted_tasks_ids[:15]: # Search window for efficiency
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        
        candidate_tugs = []
        for tug in tug_states:
            k = tug['k']
            b_id = tug['base_id']
            b_idx = abs(b_id)
            
            # C7/C8: Base Capacity Check (only if tugboat is starting its first task)
            if tug['last_node'] == str(b_id):
                if base_usage[b_idx] >= base_capacity[b_idx-1]:
                    continue
            
            # C12/C13: Time Propagation
            travel_key = f"{tug['last_node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = tug['time'] + time_matrix[travel_key]
            earliest_start = max(arrival_time, task_time_window_lower[t_idx])
            
            # C10: Time Window Check
            if earliest_start > task_time_window_upper[t_idx] + 1e-6:
                continue
            
            # C4/C11: Return to Home Base Check
            # Destination node for base b is n - b
            dest_node = num_tasks + b_idx
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            
            finish_time = earliest_start + task_service_time[t_idx]
            return_arrival = finish_time + time_matrix[return_key]
            
            if return_arrival > planning_horizon + 1e-6:
                continue
            
            # C14: Fuel Check
            fuel_to_task = time_matrix[travel_key] * tugboat_beta[k] * tug['hp']
            fuel_service = task_service_time[t_idx] * tugboat_alpha[k] * tug['hp']
            fuel_return = time_matrix[return_key] * tugboat_beta[k] * tug['hp']
            
            total_needed = tug['used_fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_needed > tugboat_fuel_capacity[k] + 1e-6:
                continue
                
            # If all checks pass, tug is feasible
            candidate_tugs.append({
                'k': k,
                'arrival': arrival_time,
                'hp': tug['hp'],
                'marginal_fuel': fuel_to_task + fuel_service,
                'base_idx': b_idx
            })
            
        # Try to form a coalition
        if not candidate_tugs: continue
        
        # Sort by arrival time and fuel efficiency
        candidate_tugs.sort(key=lambda x: (x['arrival'], x['marginal_fuel']))
        
        selected_tugs = []
        total_hp = 0.0
        for ct in candidate_tugs:
            selected_tugs.append(ct)
            total_hp += ct['hp']
            if total_hp >= req_hp and len(selected_tugs) <= task_max_tugs[t_idx]:
                break
        
        if total_hp >= req_hp and len(selected_tugs) <= task_max_tugs[t_idx]:
            # Calculate actual start time (max of all tug arrivals and window)
            actual_start = max(max(ct['arrival'] for ct in selected_tugs), task_time_window_lower[t_idx])
            
            # Scoring: Prefer earlier completion and fewer tugboats
            # We use a simple but robust score
            score = - (actual_start * 10) - (len(selected_tugs) * 5)
            
            if score > best_score:
                best_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=[ct['k'] for ct in selected_tugs],
                    task_id=task_id,
                    start_time=actual_start
                )
                
    return best_op, {}