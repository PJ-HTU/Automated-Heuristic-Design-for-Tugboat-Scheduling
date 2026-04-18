import math
import random

def clarke_wright_savings_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Multi-Base adaptation of the Clarke-Wright Savings algorithm.
    Focuses on global route efficiency by calculating potential fuel/time savings
    when linking tasks, respecting base-specific origin-return constraints.
    """
    # 1. Extract Input Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    hp_required = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix
    # Savings(i, j) = Time(Base, i) + Time(j, Base) - Time(i, j)
    # Since it's multi-base, savings depend on which base the tugboat belongs to.
    # We'll calculate a generic 'average' savings or pick the best base for each pair.
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j:
                continue
            
            # Use the home base of the first available tugboat or an average
            # For simplicity in this heuristic, we evaluate savings relative to each base
            for b_idx in range(1, num_bases + 1):
                base_node = -b_idx
                dest_node = num_tasks + b_idx
                
                key_bi = f"{base_node}_{i}"
                key_jd = f"{j}_{dest_node}"
                key_ij = f"{i}_{j}"
                
                if all(k in time_matrix for k in [key_bi, key_jd, key_ij]):
                    s_val = time_matrix[key_bi] + time_matrix[key_jd] - time_matrix[key_ij]
                    if s_val > 0:
                        savings.append({
                            'i': i, 'j': j, 'save': s_val, 'base': base_node
                        })
    
    # Sort savings in descending order
    savings.sort(key=lambda x: x['save'], reverse=True)

    # 4. Attempt to apply the best saving link
    for link in savings:
        task_i = link['i']
        task_j = link['j']
        target_base = link['base']
        
        # Find tugboats at this base that can potentially handle the link
        available_tugs = [k for k, b in enumerate(tugboat_base_map) if b == target_base]
        
        # Check if task_i or task_j are already in some route
        # In this constructive version, we look for empty tugboats to start a 'savings' chain
        # or append to existing routes if they end at task_i.
        
        for tug_id in available_tugs:
            route = current_sol.routes[tug_id]
            
            # Scenario A: Tugboat is empty, can we do Base -> i -> j -> Base?
            if len(route) == 0:
                # Check feasibility (simplified time window check)
                t_arrival_i = time_matrix.get(f"{target_base}_{task_i}", 0)
                t_start_i = max(t_arrival_i, problem_state['task_time_window_lower'][task_i-1])
                
                t_arrival_j = t_start_i + problem_state['task_service_time'][task_i-1] + time_matrix.get(f"{task_i}_{task_j}", 0)
                t_start_j = max(t_arrival_j, problem_state['task_time_window_lower'][task_j-1])
                
                if t_start_i <= problem_state['task_time_window_upper'][task_i-1] and \
                   t_start_j <= problem_state['task_time_window_upper'][task_j-1]:
                    
                    # Logic: We need to satisfy task_i's HP first
                    # For diversification, we return an AppendTaskOperator for task_i.
                    # The next iteration of the hyper-heuristic can then link task_j.
                    return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_i, start_time=t_start_i), algorithm_data

            # Scenario B: Route ends at task_i, can we append task_j?
            elif route[-1] == task_i and task_j not in completed_tasks:
                last_task = route[-1]
                prev_start = current_sol.task_start_times[last_task]
                t_arrival_j = prev_start + problem_state['task_service_time'][last_task-1] + time_matrix.get(f"{last_task}_{task_j}", 0)
                t_start_j = max(t_arrival_j, problem_state['task_time_window_lower'][task_j-1])
                
                if t_start_j <= problem_state['task_time_window_upper'][task_j-1]:
                    return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_j, start_time=t_start_j), algorithm_data

    # 5. Fallback: If no savings found, use a simple base-proximal assignment
    for task_id in uncompleted_tasks:
        for tug_id, base_id in enumerate(tugboat_base_map):
            if len(current_sol.routes[tug_id]) == 0:
                t_arrival = time_matrix.get(f"{base_id}_{task_id}", 0)
                start_time = max(t_arrival, problem_state['task_time_window_lower'][task_id-1])
                if start_time <= problem_state['task_time_window_upper'][task_id-1]:
                    return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_id, start_time=start_time), algorithm_data

    return None, algorithm_data