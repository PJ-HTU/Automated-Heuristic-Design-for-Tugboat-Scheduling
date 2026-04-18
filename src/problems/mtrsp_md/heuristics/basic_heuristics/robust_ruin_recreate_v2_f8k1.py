import random
from typing import List, Dict, Union, Tuple

def robust_ruin_recreate_v2_f8k1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Ruin and Recreate heuristic that fixes feasibility issues regarding 
    base capacity, fuel limits, and return-to-base timing.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 1. Identify tasks to ruin
    completed_tasks = list(current_sol.task_start_times.keys())
    
    if not completed_tasks:
        # If empty, try to start with any uncompleted task
        all_tasks = list(range(1, num_tasks + 1))
        random.shuffle(all_tasks)
        for task_id in all_tasks:
            op = _find_feasible_insertion(task_id, current_sol, problem_state)
            if op: return op, algorithm_data
        return None, algorithm_data

    # Ruin: Remove 1-4 random tasks
    ruin_size = min(len(completed_tasks), random.randint(1, 4))
    tasks_to_ruin = random.sample(completed_tasks, ruin_size)
    
    # 2. Create Ruined Solution
    new_routes = [route[:] for route in current_sol.routes]
    new_task_tugboats = {tid: tugs[:] for tid, tugs in current_sol.task_tugboats.items() if tid not in tasks_to_ruin}
    new_task_start_times = {tid: val for tid, val in current_sol.task_start_times.items() if tid not in tasks_to_ruin}
    
    for r_idx in range(len(new_routes)):
        new_routes[r_idx] = [tid for tid in new_routes[r_idx] if tid not in tasks_to_ruin]
    
    from copy import deepcopy
    # Simple reconstruction of a Solution object for internal checks
    # Note: Using the Solution class provided in the context
    ruined_sol = type(current_sol)(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        tugboat_base_assignment=current_sol.tugboat_base_assignment,
        num_tasks=num_tasks,
        num_bases=problem_state['num_bases']
    )
    
    # 3. Recreate Phase
    random.shuffle(tasks_to_ruin)
    for task_id in tasks_to_ruin:
        op = _find_feasible_insertion(task_id, ruined_sol, problem_state)
        if op:
            return op, algorithm_data
            
    return None, algorithm_data

def _find_feasible_insertion(task_id: int, sol, problem_state: dict):
    """Finds a feasible AppendTaskOperator for task_id."""
    num_tasks = problem_state['num_tasks']
    hp_req = problem_state['task_min_horsepower'][task_id-1]
    max_tugs = problem_state['task_max_tugs'][task_id-1]
    
    # Filter tugboats that are already at base capacity
    base_counts = {}
    for tug_idx, route in enumerate(sol.routes):
        if len(route) > 0:
            b_idx = abs(sol.tugboat_base_assignment[tug_idx]) - 1
            base_counts[b_idx] = base_counts.get(b_idx, 0) + 1
            
    # Try to find a combination of tugboats
    available_tugs = list(range(problem_state['num_tugboats']))
    # Heuristic: prioritize tugboats already used or from bases with more capacity
    random.shuffle(available_tugs)
    
    selected_tugs = []
    current_hp = 0.0
    
    for tug_id in available_tugs:
        # Check Base Capacity if this tugboat is starting a new route
        if len(sol.routes[tug_id]) == 0:
            b_idx = abs(sol.tugboat_base_assignment[tug_id]) - 1
            if base_counts.get(b_idx, 0) >= problem_state['base_capacity'][b_idx]:
                continue
        
        # Check if tugboat can reach this task and return to base within fuel/time
        is_feasible, start_time = _check_tug_feasibility(tug_id, task_id, sol, problem_state)
        if is_feasible:
            selected_tugs.append(tug_id)
            current_hp += problem_state['tugboat_horsepower'][tug_id]
            if current_hp >= hp_req and len(selected_tugs) <= max_tugs:
                # Found a valid set
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=start_time)
            if len(selected_tugs) >= max_tugs:
                # Reset and try different combination if max tugs reached without HP
                selected_tugs = []
                current_hp = 0.0
                
    return None

def _check_tug_feasibility(tug_id: int, task_id: int, sol, problem_state: dict) -> Tuple[bool, float]:
    """Checks Time, Fuel, and Return-to-Base constraints for a single tugboat."""
    route = sol.routes[tug_id]
    base_id = sol.tugboat_base_assignment[tug_id] # negative
    dest_node = problem_state['num_tasks'] + abs(base_id)
    
    hp = problem_state['tugboat_horsepower'][tug_id]
    alpha = problem_state['tugboat_alpha'][tug_id]
    beta = problem_state['tugboat_beta'][tug_id]
    fuel_cap = problem_state['tugboat_fuel_capacity'][tug_id]
    
    # 1. Calculate Arrival Time and Cumulative Fuel
    current_fuel = 0.0
    current_time = 0.0
    prev_node = base_id
    
    # Existing route
    for r_task in route:
        # Travel to task
        travel_key = f"{prev_node}_{r_task}"
        t_travel = problem_state['time_matrix'].get(travel_key, problem_state['big_M'])
        current_time = max(current_time + t_travel, problem_state['task_time_window_lower'][r_task-1])
        current_fuel += t_travel * beta * hp
        
        # Check time window
        if current_time > problem_state['task_time_window_upper'][r_task-1]: return False, 0
        
        # Service
        t_service = problem_state['task_service_time'][r_task-1]
        current_time += t_service
        current_fuel += t_service * alpha * hp
        prev_node = r_task

    # 2. Append New Task
    travel_to_new = f"{prev_node}_{task_id}"
    t_to_new = problem_state['time_matrix'].get(travel_to_new, problem_state['big_M'])
    arrival_at_new = max(current_time + t_to_new, problem_state['task_time_window_lower'][task_id-1])
    
    # Feasibility checks for new task
    if arrival_at_new > problem_state['task_time_window_upper'][task_id-1]: return False, 0
    
    fuel_to_new = t_to_new * beta * hp
    service_fuel = problem_state['task_service_time'][task_id-1] * alpha * hp
    
    # 3. Return to Base (Critical for feasibility)
    t_service_new = problem_state['task_service_time'][task_id-1]
    travel_to_base = f"{task_id}_{dest_node}"
    t_to_base = problem_state['time_matrix'].get(travel_to_base, problem_state['big_M'])
    
    return_time = arrival_at_new + t_service_new + t_to_base
    fuel_to_base = t_to_base * beta * hp
    
    total_fuel = current_fuel + fuel_to_new + service_fuel + fuel_to_base
    
    if return_time > problem_state['planning_horizon']: return False, 0
    if total_fuel > fuel_cap: return False, 0
    
    return True, arrival_at_new