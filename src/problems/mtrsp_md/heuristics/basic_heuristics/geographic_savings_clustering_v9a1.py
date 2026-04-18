import math
import random

def geographic_savings_clustering_v9a1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Multi-Base Savings-based heuristic (Clarke & Wright adaptation).
    Focuses on identifying task pairs (i, j) that maximize travel time savings 
    while respecting base-to-tugboat constraints and collaborative requirements.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    task_min_hp = problem_state['task_min_horsepower']
    tugboat_hp = problem_state['tugboat_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    lower_tw = problem_state['task_time_window_lower']
    upper_tw = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    current_sol = problem_state['current_solution']

    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix
    # Savings S(i,j) = Time(Base, i) + Time(j, Base) - Time(i, j)
    # Since we have multiple bases, we calculate savings relative to the home base of tugboats
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            
            # For each base, calculate the potential savings if a tugboat from that base did i then j
            for b_idx in range(1, problem_state['num_bases'] + 1):
                base_node = -b_idx
                dest_node = num_tasks + b_idx
                
                t_bi = time_matrix.get(f"{base_node}_{i}", 9999)
                t_jd = time_matrix.get(f"{j}_{dest_node}", 9999)
                t_ij = time_matrix.get(f"{i}_{j}", 9999)
                
                # Traditional savings formula adapted for multi-base
                s_val = t_bi + t_jd - t_ij
                if s_val > 0:
                    savings.append({
                        'pair': (i, j),
                        'base': base_node,
                        'value': s_val
                    })

    # Sort savings in descending order
    savings.sort(key=lambda x: x['value'], reverse=True)

    # 4. Attempt to apply the best savings pair
    for s in savings:
        task_i, task_j = s['pair']
        base_id = s['base']
        
        # Find available tugboats from this base
        eligible_tugs = [k for k, b in enumerate(tugboat_base_assignment) if b == base_id]
        
        for k in eligible_tugs:
            route = current_sol.routes[k]
            
            # Strategy: If route is empty, try to start with task_i
            # If route ends with task_i, try to append task_j
            if not route:
                target_task = task_i
                prev_node = base_id
                arrival_time = time_matrix.get(f"{prev_node}_{target_task}", 0)
            elif route[-1] == task_i:
                target_task = task_j
                prev_task = route[-1]
                prev_start = current_sol.task_start_times[prev_task]
                arrival_time = prev_start + service_times[prev_task-1] + time_matrix.get(f"{prev_task}_{target_task}", 0)
            else:
                continue

            # Feasibility Check (Simple)
            start_time = max(arrival_time, lower_tw[target_task-1])
            if start_time <= upper_tw[target_task-1]:
                
                # Check Horsepower (Collaborative logic)
                # If task already has some tugboats assigned, add this one
                current_assigned = current_sol.task_tugboats.get(target_task, [])
                if len(current_assigned) < task_max_tugs[target_task-1]:
                    
                    # Check if adding this tugboat helps or is needed
                    current_hp = sum(tugboat_hp[tid] for tid in current_assigned)
                    if current_hp < task_min_hp[target_task-1]:
                        return AppendTaskOperator(tugboat_ids=k, task_id=target_task, start_time=start_time), algorithm_data

    # 5. Fallback: If no geometric savings yield a pair, pick the uncompleted task 
    # with the earliest time window and assign the most powerful available tugboat from its nearest base.
    if uncompleted_tasks:
        fallback_task = min(uncompleted_tasks, key=lambda t: lower_tw[t-1])
        # Find any tugboat that can reach it
        for k in range(num_tugboats):
            base_node = tugboat_base_assignment[k]
            route = current_sol.routes[k]
            if not route:
                arrival = time_matrix.get(f"{base_node}_{fallback_task}", 0)
                start = max(arrival, lower_tw[fallback_task-1])
                if start <= upper_tw[fallback_task-1]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=fallback_task, start_time=start), algorithm_data

    return None, algorithm_data