import math

def clarke_wright_savings_a8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Multi-Base Clarke-Wright Savings heuristic to improve routing efficiency.
    Strategies used: clarke_wright_savings, base_load_balancing.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    sol = problem_state['current_solution']
    
    # Identify unserved tasks
    served_tasks = set(sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Savings Calculation (Classic CW Logic adapted for Multi-Base)
    # Saving(i, j) = Cost(Base, i) + Cost(j, Base) - Cost(i, j)
    # We focus on fuel consumption (transit) as the cost metric.
    best_op = None
    max_saving = -float('inf')

    # Try to find a task to insert or a way to build a route
    for task_id in unserved_tasks:
        # Check requirements
        needed_hp = task_min_hp[task_id - 1]
        
        # Strategy: Find a tugboat that can either start a new route or extend one
        for k in range(num_tugboats):
            base_idx = tug_base[k] # e.g., -1
            base_origin = base_idx
            base_dest = num_tasks + abs(base_idx)
            
            route = sol.routes[k]
            
            # Case A: Append to existing route
            if len(route) > 0:
                last_task = route[-1]
                t_arrival = sol.task_start_times[last_task] + problem_state['task_service_time'][last_task-1]
                
                # Travel from last task to new task
                travel_key = f"{last_task}_{task_id}"
                if travel_key not in time_matrix: continue
                
                transit_time = time_matrix[travel_key]
                arrival_at_new = t_arrival + transit_time
                
                # Check Time Window
                if arrival_at_new <= problem_state['task_time_window_upper'][task_id-1]:
                    start_time = max(arrival_at_new, problem_state['task_time_window_lower'][task_id-1])
                    
                    # Calculate Saving: (Last->Base) + (Base->New) - (Last->New)
                    # Simplified to prioritize proximity and window fit
                    saving = (time_matrix.get(f"{last_task}_{base_dest}", 0) - transit_time)
                    
                    if saving > max_saving:
                        # Basic HP check for single-tug assignment
                        if tug_hp[k] >= needed_hp or task_max_tugs[task_id-1] > 1:
                            max_saving = saving
                            best_op = AppendTaskOperator(k, task_id, start_time)
            
            # Case B: New route from base (if capacity allows)
            else:
                # Check base departure capacity
                current_base_usage = sum(1 for r in sol.routes if len(r) > 0 and tug_base[sol.routes.index(r)] == base_idx)
                if current_base_usage < problem_state['base_capacity'][abs(base_idx)-1]:
                    travel_key = f"{base_origin}_{task_id}"
                    if travel_key not in time_matrix: continue
                    
                    arrival_time = time_matrix[travel_key]
                    if arrival_time <= problem_state['task_time_window_upper'][task_id-1]:
                        start_time = max(arrival_time, problem_state['task_time_window_lower'][task_id-1])
                        
                        # Savings for starting new: prioritize tasks close to base
                        saving = -arrival_time 
                        
                        if saving > max_saving:
                            if tug_hp[k] >= needed_hp or task_max_tugs[task_id-1] > 1:
                                max_saving = saving
                                best_op = AppendTaskOperator(k, task_id, start_time)

    # 3. Handle collaborative tasks if no simple append is found
    # (If a task requires more HP than any single tug can provide)
    if not best_op and unserved_tasks:
        target_task = unserved_tasks[0]
        # Greedily pick top K tugboats from nearest bases
        potential_tugs = []
        for k in range(num_tugboats):
            base_origin = tug_base[k]
            travel_key = f"{base_origin}_{target_task}"
            if travel_key in time_matrix:
                potential_tugs.append((k, time_matrix[travel_key]))
        
        potential_tugs.sort(key=lambda x: x[1])
        selected_tugs = []
        current_hp = 0
        earliest_start = 0
        
        for k_id, t_travel in potential_tugs:
            if len(sol.routes[k_id]) == 0:
                selected_tugs.append(k_id)
                current_hp += tug_hp[k_id]
                earliest_start = max(earliest_start, t_travel)
                if current_hp >= task_min_hp[target_task-1] or len(selected_tugs) >= task_max_tugs[target_task-1]:
                    break
        
        if selected_tugs and current_hp >= task_min_hp[target_task-1]:
            start_time = max(earliest_start, problem_state['task_time_window_lower'][target_task-1])
            if start_time <= problem_state['task_time_window_upper'][target_task-1]:
                best_op = AppendTaskOperator(selected_tugs, target_task, start_time)

    return best_op, algorithm_data