from src.problems.mtrsp.components import *

def earliest_deadline_first_a7d7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """Earliest Deadline First constructive heuristic for MTRSP.
    
    Algorithm workflow:
    1. Identify all unassigned tasks from the current solution
    2. Select the unassigned task with the earliest time window upper bound (deadline)
    3. Find the minimum number of tugboats that collectively provide sufficient horsepower
    4. For each selected tugboat, find the insertion position that minimizes additional travel time
    5. Return an InsertTaskOperator to insert the task at the best positions
    
    The algorithm terminates when no unassigned tasks remain or no feasible tugboat assignment exists.
    
    Hyper-parameters in kwargs:
    - fuel_safety_margin (float, default=0.05): Safety margin for fuel capacity (5% buffer)
    
    Args:
        problem_state (dict): Contains num_tasks, num_tugboats, task parameters, tugboat parameters,
            time_matrix, planning_horizon, and current_solution
        algorithm_data (dict): Not used in this stateless constructive heuristic
        
    Returns:
        InsertTaskOperator or None: Operator to insert the selected task, or None if no feasible insertion
        dict: Empty dictionary (no algorithm data updated)
    """
    fuel_safety_margin = kwargs.get('fuel_safety_margin', 0.05)
    
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    current_solution = problem_state['current_solution']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, {}
    
    selected_task = min(unassigned_tasks, key=lambda t: task_time_window_upper[t - 1])
    task_idx = selected_task - 1
    required_horsepower = task_min_horsepower[task_idx]
    max_tugboats_allowed = task_max_tugs[task_idx]
    service_time = task_service_time[task_idx]
    time_window_lower = task_time_window_lower[task_idx]
    time_window_upper = task_time_window_upper[task_idx]
    
    def calculate_current_fuel(tugboat_id):
        route = current_solution.routes[tugboat_id]
        fuel = 0.0
        for task_id in route:
            fuel += tugboat_alpha[tugboat_id] * tugboat_horsepower[tugboat_id] * task_service_time[task_id - 1]
        if len(route) > 0:
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'0_{route[0]}', 0.0)
            for i in range(len(route) - 1):
                fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{route[i]}_{route[i+1]}', 0.0)
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{route[-1]}_{num_tasks + 1}', 0.0)
        return fuel
    
    def calculate_insertion_fuel(tugboat_id, position):
        route = current_solution.routes[tugboat_id]
        fuel = tugboat_alpha[tugboat_id] * tugboat_horsepower[tugboat_id] * service_time
        if len(route) == 0:
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'0_{selected_task}', 0.0)
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{selected_task}_{num_tasks + 1}', 0.0)
        elif position == 0:
            old_first = route[0]
            fuel -= tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'0_{old_first}', 0.0)
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'0_{selected_task}', 0.0)
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{selected_task}_{old_first}', 0.0)
        elif position == len(route):
            old_last = route[-1]
            fuel -= tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{old_last}_{num_tasks + 1}', 0.0)
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{old_last}_{selected_task}', 0.0)
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{selected_task}_{num_tasks + 1}', 0.0)
        else:
            prev_task = route[position - 1]
            next_task = route[position]
            fuel -= tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{prev_task}_{next_task}', 0.0)
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{prev_task}_{selected_task}', 0.0)
            fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * time_matrix.get(f'{selected_task}_{next_task}', 0.0)
        return fuel
    
    def calculate_earliest_start(tugboat_id, position):
        route = current_solution.routes[tugboat_id]
        if len(route) == 0 or position == 0:
            return time_matrix.get(f'0_{selected_task}', 0.0)
        else:
            prev_task = route[position - 1]
            prev_start = current_solution.task_start_times.get(prev_task, time_window_lower[prev_task - 1])
            prev_service = task_service_time[prev_task - 1]
            travel_time = time_matrix.get(f'{prev_task}_{selected_task}', 0.0)
            return prev_start + prev_service + travel_time
    
    tugboat_candidates = sorted(range(num_tugboats), key=lambda k: -tugboat_horsepower[k])
    
    best_assignment = None
    best_total_travel = float('inf')
    
    for num_tugs in range(1, min(max_tugboats_allowed, num_tugboats) + 1):
        from itertools import combinations
        for tugboat_combo in combinations(tugboat_candidates, num_tugs):
            total_hp = sum(tugboat_horsepower[k] for k in tugboat_combo)
            if total_hp < required_horsepower:
                continue
            
            feasible = True
            positions = []
            start_time = 0.0
            total_travel_time = 0.0
            
            for tugboat_id in tugboat_combo:
                current_fuel = calculate_current_fuel(tugboat_id)
                route = current_solution.routes[tugboat_id]
                best_pos = None
                best_travel = float('inf')
                best_start = None
                
                for pos in range(len(route) + 1):
                    additional_fuel = calculate_insertion_fuel(tugboat_id, pos)
                    if current_fuel + additional_fuel > tugboat_fuel_capacity[tugboat_id] * (1 - fuel_safety_margin):
                        continue
                    
                    earliest_start = calculate_earliest_start(tugboat_id, pos)
                    if earliest_start > time_window_upper or earliest_start + service_time > planning_horizon:
                        continue
                    
                    actual_start = max(earliest_start, time_window_lower)
                    
                    if len(route) == 0:
                        travel = time_matrix.get(f'0_{selected_task}', 0.0) + time_matrix.get(f'{selected_task}_{num_tasks + 1}', 0.0)
                    elif pos == 0:
                        travel = time_matrix.get(f'0_{selected_task}', 0.0) + time_matrix.get(f'{selected_task}_{route[0]}', 0.0) - time_matrix.get(f'0_{route[0]}', 0.0)
                    elif pos == len(route):
                        travel = time_matrix.get(f'{route[-1]}_{selected_task}', 0.0) + time_matrix.get(f'{selected_task}_{num_tasks + 1}', 0.0) - time_matrix.get(f'{route[-1]}_{num_tasks + 1}', 0.0)
                    else:
                        travel = time_matrix.get(f'{route[pos-1]}_{selected_task}', 0.0) + time_matrix.get(f'{selected_task}_{route[pos]}', 0.0) - time_matrix.get(f'{route[pos-1]}_{route[pos]}', 0.0)
                    
                    if travel < best_travel:
                        best_travel = travel
                        best_pos = pos
                        best_start = actual_start
                
                if best_pos is None:
                    feasible = False
                    break
                
                positions.append(best_pos)
                start_time = max(start_time, best_start)
                total_travel_time += best_travel
            
            if feasible and total_travel_time < best_total_travel:
                best_total_travel = total_travel_time
                best_assignment = (list(tugboat_combo), positions, start_time)
        
        if best_assignment is not None:
            break
    
    if best_assignment is None:
        return None, {}
    
    tugboat_ids, positions, start_time = best_assignment
    return InsertTaskOperator(tugboat_ids=tugboat_ids, task_id=selected_task, positions=positions, start_time=start_time), {}