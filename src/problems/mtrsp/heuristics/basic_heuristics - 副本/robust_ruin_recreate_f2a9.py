import random
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def robust_ruin_recreate_f2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Ruin-and-Recreate with strict feasibility checking for time windows, 
    fuel capacity, and subsequent task shifts.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    
    # Initialize algorithm data
    if 'ruined_tasks' not in algorithm_data:
        algorithm_data['ruined_tasks'] = []

    # --- PHASE 1: RUIN ---
    if not algorithm_data['ruined_tasks']:
        assigned_tasks = list(current_sol.task_tugboats.keys())
        if assigned_tasks:
            # Ruin 15-25% of tasks to allow significant re-optimization
            ruin_count = max(1, int(len(assigned_tasks) * random.uniform(0.15, 0.25)))
            ruined_selection = random.sample(assigned_tasks, ruin_count)
            algorithm_data['ruined_tasks'] = ruined_selection

    # --- PHASE 2: RECREATE ---
    target_tasks = algorithm_data['ruined_tasks'] if algorithm_data['ruined_tasks'] else problem_state['get_unassigned_tasks']()
    
    if not target_tasks:
        return None, algorithm_data

    # Shuffle target tasks to avoid getting stuck in the same local optima
    random.shuffle(target_tasks)
    task_id = target_tasks.pop(0)
    algorithm_data['ruined_tasks'] = target_tasks

    # Get task parameters
    idx = task_id - 1
    min_hp_req = problem_state['task_min_horsepower'][idx]
    tw_low = problem_state['task_time_window_lower'][idx]
    tw_high = problem_state['task_time_window_upper'][idx]
    duration = problem_state['task_service_time'][idx]

    best_op = None
    min_cost = float('inf')

    # Iterate through tugboats to find a feasible insertion
    # We focus on single-tugboat feasibility first for efficiency
    for k in range(problem_state['num_tugboats']):
        hp_k = problem_state['tugboat_horsepower'][k]
        if hp_k < min_hp_req:
            continue
            
        route = current_sol.routes[k]
        fuel_cap = problem_state['tugboat_fuel_capacity'][k]
        alpha_k = problem_state['tugboat_alpha'][k]
        beta_k = problem_state['tugboat_beta'][k]

        # Try every insertion position
        for pos in range(len(route) + 1):
            # 1. Calculate the start time for the NEW task at this position
            prev_node = 0 if pos == 0 else route[pos-1]
            
            # Use time matrix to find travel from previous location (0 or exit of prev task)
            travel_key = f"{prev_node}_{task_id}"
            travel_to_task = time_matrix.get(travel_key, 0.0)
            
            if pos == 0:
                ready_time = travel_to_task
            else:
                prev_start = current_sol.task_start_times[prev_node]
                prev_dur = problem_state['task_service_time'][prev_node-1]
                ready_time = prev_start + prev_dur + travel_to_task
            
            new_task_start = max(tw_low, ready_time)
            
            # FEASIBILITY CHECK: Time Window and Planning Horizon
            if new_task_start > tw_high or (new_task_start + duration) > problem_state['planning_horizon']:
                continue

            # 2. FEASIBILITY CHECK: Subsequent tasks in the route (Shift Analysis)
            feasible_shift = True
            current_node_time = new_task_start + duration
            current_node_id = task_id
            
            # Check impact on all tasks following the insertion point
            for i in range(pos, len(route)):
                next_task_id = route[i]
                travel_next_key = f"{current_node_id}_{next_task_id}"
                travel_time = time_matrix.get(travel_next_key, 0.0)
                
                next_ready = current_node_time + travel_time
                next_start = max(problem_state['task_time_window_lower'][next_task_id-1], next_ready)
                
                if next_start > problem_state['task_time_window_upper'][next_task_id-1] or \
                   (next_start + problem_state['task_service_time'][next_task_id-1]) > problem_state['planning_horizon']:
                    feasible_shift = False
                    break
                
                current_node_time = next_start + problem_state['task_service_time'][next_task_id-1]
                current_node_id = next_task_id

            if not feasible_shift:
                continue

            # 3. FEASIBILITY CHECK: Fuel Capacity
            # Calculate total fuel for the hypothetical new route
            temp_route = route[:pos] + [task_id] + route[pos:]
            total_fuel = 0
            curr_loc = 0
            curr_time_pointer = 0 # Not strictly needed for fuel but for logic
            
            for r_task in temp_route:
                t_idx = r_task - 1
                # Travel fuel
                t_time = time_matrix.get(f"{curr_loc}_{r_task}", 0.0)
                total_fuel += beta_k * hp_k * t_time
                # Service fuel
                total_fuel += alpha_k * hp_k * problem_state['task_service_time'][t_idx]
                curr_loc = r_task
            
            # Return to depot fuel
            total_fuel += beta_k * hp_k * time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0)
            
            if total_fuel > fuel_cap:
                continue

            # 4. Cost Evaluation (Fuel + Detour Penalty)
            # We prefer earlier starts and shorter travel times
            cost = total_fuel + (new_task_start * 10)
            
            if cost < min_cost:
                min_cost = cost
                best_op = InsertTaskOperator(
                    tugboat_ids=k,
                    task_id=task_id,
                    positions=pos,
                    start_time=new_task_start
                )

    return best_op, algorithm_data