from src.problems.mtrsp_mb.components import *
import math

def greedy_fuel_efficiency_insertion_e660(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Greedy Fuel-Efficiency Insertion Heuristic for MTRSP-MB.

    This algorithm identifies the uncompleted task that can be inserted into the current schedule 
    with the minimum incremental fuel consumption. It evaluates uncompleted tasks and searches 
    for the best combination of tugboats and insertion positions that satisfy horsepower, 
    time window, and fuel constraints.

    Hyper-parameters (kwargs):
        - max_candidates (int): Number of top uncompleted tasks to consider (default: 5).

    Workflow:
        1. Identify all tasks not yet present in the current solution.
        2. For each uncompleted task:
            a. Filter tugboats that can feasibly reach the task within its time window.
            b. Evaluate all possible insertion positions in each tugboat's current route.
            c. Calculate the incremental fuel cost (transit + service).
            d. If the task requires multiple tugboats (horsepower), find the cheapest combination.
        3. Select the task-tugboat-position combination with the absolute minimum fuel increase.
        4. Return an InsertTaskOperator for that specific assignment.
    
    Returns:
        InsertTaskOperator: The operator to insert the selected task.
        dict: Updated algorithm data (empty).
    """
    # 1. Extract necessary data directly from problem_state
    # Based on the error, the keys are at the top level or structured differently than 'Input_Data'
    num_tasks = problem_state.get('num_tasks')
    num_tugboats = problem_state.get('num_tugboats')
    time_matrix = problem_state.get('time_matrix')
    task_min_hp = problem_state.get('task_min_horsepower')
    task_max_tugs = problem_state.get('task_max_tugs')
    tug_hp = problem_state.get('tugboat_horsepower')
    tug_alpha = problem_state.get('tugboat_alpha')
    tug_beta = problem_state.get('tugboat_beta')
    tug_base = problem_state.get('tugboat_base_assignment')
    tw_lower = problem_state.get('task_time_window_lower')
    tw_upper = problem_state.get('task_time_window_upper')
    service_dur = problem_state.get('task_service_time')
    solution = problem_state.get('current_solution')
    
    # Safety check for required data
    if any(v is None for v in [num_tasks, num_tugboats, time_matrix, solution]):
        return None, {}

    # Hyper-parameters
    max_candidates = kwargs.get('max_candidates', 5)
    
    # 2. Identify uncompleted tasks (z_s = 0)
    completed_tasks = set(solution.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, {}

    best_overall_cost = float('inf')
    best_op = None

    # 3. Iterate through uncompleted tasks to find the cheapest insertion
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        tugboat_options = []
        for k in range(num_tugboats):
            route = solution.routes[k]
            home_base = tug_base[k] # e.g., -1
            
            # Try all possible insertion positions (0 to len(route))
            for pos in range(len(route) + 1):
                # Node before and node after
                # Base origin node is home_base (negative)
                # Base destination node is num_tasks + abs(home_base)
                prev_node = home_base if pos == 0 else route[pos-1]
                next_node = (num_tasks + abs(home_base)) if pos == len(route) else route[pos]
                
                # Check Time Feasibility
                if pos == 0:
                    arrival_time = time_matrix.get(f"{home_base}_{task_id}", 1000.0)
                else:
                    prev_start = solution.task_start_times.get(prev_node, 0.0)
                    arrival_time = prev_start + service_dur[prev_node-1] + time_matrix.get(f"{prev_node}_{task_id}", 1000.0)
                
                start_time = max(arrival_time, tw_lower[idx])
                
                if start_time > tw_upper[idx]:
                    continue
                
                # Calculate incremental fuel
                fuel_service = tug_alpha[k] * tug_hp[k] * service_dur[idx]
                
                d_prev_task = time_matrix.get(f"{prev_node}_{task_id}", 1000.0)
                d_task_next = time_matrix.get(f"{task_id}_{next_node}", 1000.0)
                d_prev_next = time_matrix.get(f"{prev_node}_{next_node}", 1000.0)
                
                fuel_transit_inc = tug_beta[k] * tug_hp[k] * (d_prev_task + d_task_next - d_prev_next)
                total_inc_fuel = fuel_service + fuel_transit_inc
                
                tugboat_options.append({
                    'tug_id': k,
                    'pos': pos,
                    'cost': total_inc_fuel,
                    'hp': tug_hp[k],
                    'start_time': start_time
                })

        if not tugboat_options:
            continue
            
        # Greedy selection of tugboats for this task to satisfy HP
        tugboat_options.sort(key=lambda x: x['cost'])
        
        selected_tugs = []
        current_hp = 0.0
        current_cost = 0.0
        latest_arrival = 0.0
        
        for opt in tugboat_options:
            # Check if tugboat already assigned to this task (shouldn't happen with insert but safety first)
            if any(s['tug_id'] == opt['tug_id'] for s in selected_tugs):
                continue
                
            selected_tugs.append(opt)
            current_hp += opt['hp']
            current_cost += opt['cost']
            latest_arrival = max(latest_arrival, opt['start_time'])
            
            if current_hp >= required_hp:
                break
        
        # Check if selection is valid
        if current_hp >= required_hp and len(selected_tugs) <= max_tugs_allowed:
            if current_cost < best_overall_cost:
                if latest_arrival <= tw_upper[idx]:
                    best_overall_cost = current_cost
                    best_op = InsertTaskOperator(
                        tugboat_ids=[o['tug_id'] for o in selected_tugs],
                        task_id=task_id,
                        positions=[o['pos'] for o in selected_tugs],
                        start_time=latest_arrival
                    )

    return best_op, {}