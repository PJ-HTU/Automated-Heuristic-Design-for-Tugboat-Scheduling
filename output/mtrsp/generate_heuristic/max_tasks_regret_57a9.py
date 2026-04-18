from src.problems.mtrsp.components import *
import itertools


def max_tasks_regret_57a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """Max-Tasks Regret-based constructive heuristic for MTRSP.
    
    This heuristic constructs a solution iteratively by selecting unassigned tasks based on regret values.
    Regret is defined as the difference in fuel cost between the best feasible tugboat assignment 
    and the second-best feasible assignment for a task. Tasks with higher regret are prioritized.
    
    Algorithm workflow:
    1. Identify all unassigned tasks
    2. For each unassigned task, enumerate feasible tugboat combinations
    3. Calculate fuel cost for each combination
    4. Compute regret = fuel_cost(2nd_best) - fuel_cost(best)
    5. Select task with maximum regret
    6. Assign tugboats using the best combination
    7. Insert at the earliest feasible position in each tugboat's route
    
    Returns None when all tasks are assigned or no feasible assignment exists.
    
    Hyperparameters (in **kwargs):
    - max_combinations_per_task (int, default=50): Maximum tugboat combinations to evaluate per task
    - regret_tolerance (float, default=0.01): Minimum regret value to consider (kg)
    
    Args:
        problem_state (dict): Contains num_tasks, num_tugboats, task parameters, tugboat parameters,
            time_matrix, planning_horizon, current_solution
        algorithm_data (dict): Not used (stateless heuristic)
        
    Returns:
        InsertTaskOperator: Operator to insert selected task, or None if no feasible insertion
        dict: Empty dictionary (no algorithm data to update)
    """
    # Extract hyperparameters
    max_combinations = kwargs.get('max_combinations_per_task', 50)
    regret_tolerance = kwargs.get('regret_tolerance', 0.01)
    
    # Extract problem data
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
    
    # Identify unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, {}
    
    # Calculate fuel consumed by each tugboat
    tugboat_fuel_used = []
    for k in range(num_tugboats):
        fuel = 0.0
        route = current_solution.routes[k]
        for task_id in route:
            fuel += tugboat_alpha[k] * tugboat_horsepower[k] * task_service_time[task_id - 1]
        if route:
            fuel += tugboat_beta[k] * tugboat_horsepower[k] * time_matrix.get(f'0_{route[0]}', 0.0)
            for i in range(len(route) - 1):
                fuel += tugboat_beta[k] * tugboat_horsepower[k] * time_matrix.get(f'{route[i]}_{route[i+1]}', 0.0)
            fuel += tugboat_beta[k] * tugboat_horsepower[k] * time_matrix.get(f'{route[-1]}_{num_tasks + 1}', 0.0)
        tugboat_fuel_used.append(fuel)
    
    # Evaluate each unassigned task
    task_regrets = {}
    task_best_assignments = {}
    
    for task_id in unassigned_tasks:
        task_idx = task_id - 1
        required_hp = task_min_horsepower[task_idx]
        max_tugs = task_max_tugs[task_idx]
        
        # Generate tugboat combinations
        feasible_options = []
        
        for num_tugs in range(1, min(max_tugs, num_tugboats) + 1):
            combinations = list(itertools.combinations(range(num_tugboats), num_tugs))
            if len(combinations) > max_combinations:
                combinations = combinations[:max_combinations]
            
            for tug_combo in combinations:
                # Check horsepower
                total_hp = sum(tugboat_horsepower[k] for k in tug_combo)
                if total_hp < required_hp:
                    continue
                
                # Find best insertion positions for this combination
                best_fuel = float('inf')
                best_positions = None
                best_start_time = None
                
                # Try all position combinations
                position_ranges = [list(range(len(current_solution.routes[k]) + 1)) for k in tug_combo]
                for positions in itertools.product(*position_ranges):
                    # Calculate earliest feasible start time
                    earliest_times = []
                    for k, pos in zip(tug_combo, positions):
                        route = current_solution.routes[k]
                        if pos == 0:
                            t = time_matrix.get(f'0_{task_id}', 0.0)
                        else:
                            prev_task = route[pos - 1]
                            prev_start = current_solution.task_start_times.get(prev_task, 0.0)
                            prev_service = task_service_time[prev_task - 1]
                            t = prev_start + prev_service + time_matrix.get(f'{prev_task}_{task_id}', 0.0)
                        earliest_times.append(max(t, task_time_window_lower[task_idx]))
                    
                    start_time = max(earliest_times)
                    
                    # Check time feasibility
                    if start_time > task_time_window_upper[task_idx]:
                        continue
                    if start_time + task_service_time[task_idx] > planning_horizon:
                        continue
                    
                    # Check subsequent tasks
                    feasible = True
                    for k, pos in zip(tug_combo, positions):
                        route = current_solution.routes[k]
                        if pos < len(route):
                            next_task = route[pos]
                            completion = start_time + task_service_time[task_idx]
                            travel = time_matrix.get(f'{task_id}_{next_task}', 0.0)
                            if completion + travel > task_time_window_upper[next_task - 1]:
                                feasible = False
                                break
                    
                    if not feasible:
                        continue
                    
                    # Calculate fuel cost
                    fuel_cost = 0.0
                    fuel_feasible = True
                    for k, pos in zip(tug_combo, positions):
                        route = current_solution.routes[k]
                        service_fuel = tugboat_alpha[k] * tugboat_horsepower[k] * task_service_time[task_idx]
                        
                        if pos == 0 and len(route) == 0:
                            travel_fuel = tugboat_beta[k] * tugboat_horsepower[k] * (
                                time_matrix.get(f'0_{task_id}', 0.0) + 
                                time_matrix.get(f'{task_id}_{num_tasks + 1}', 0.0)
                            )
                        elif pos == 0:
                            old = time_matrix.get(f'0_{route[0]}', 0.0)
                            new = time_matrix.get(f'0_{task_id}', 0.0) + time_matrix.get(f'{task_id}_{route[0]}', 0.0)
                            travel_fuel = tugboat_beta[k] * tugboat_horsepower[k] * (new - old)
                        elif pos == len(route):
                            old = time_matrix.get(f'{route[-1]}_{num_tasks + 1}', 0.0)
                            new = time_matrix.get(f'{route[-1]}_{task_id}', 0.0) + time_matrix.get(f'{task_id}_{num_tasks + 1}', 0.0)
                            travel_fuel = tugboat_beta[k] * tugboat_horsepower[k] * (new - old)
                        else:
                            old = time_matrix.get(f'{route[pos-1]}_{route[pos]}', 0.0)
                            new = time_matrix.get(f'{route[pos-1]}_{task_id}', 0.0) + time_matrix.get(f'{task_id}_{route[pos]}', 0.0)
                            travel_fuel = tugboat_beta[k] * tugboat_horsepower[k] * (new - old)
                        
                        total_fuel = tugboat_fuel_used[k] + service_fuel + travel_fuel
                        if total_fuel > tugboat_fuel_capacity[k]:
                            fuel_feasible = False
                            break
                        
                        fuel_cost += service_fuel + travel_fuel
                    
                    if fuel_feasible and fuel_cost < best_fuel:
                        best_fuel = fuel_cost
                        best_positions = positions
                        best_start_time = start_time
                
                if best_positions is not None:
                    feasible_options.append((best_fuel, tug_combo, best_positions, best_start_time))
        
        if len(feasible_options) == 0:
            continue
        
        # Sort by fuel cost
        feasible_options.sort(key=lambda x: x[0])
        
        # Calculate regret
        if len(feasible_options) >= 2:
            regret = feasible_options[1][0] - feasible_options[0][0]
        else:
            regret = 0.0
        
        task_regrets[task_id] = regret
        task_best_assignments[task_id] = feasible_options[0]
    
    if not task_regrets:
        return None, {}
    
    # Select task with maximum regret
    selected_task = max(task_regrets, key=task_regrets.get)
    best_fuel, best_tugs, best_positions, best_start_time = task_best_assignments[selected_task]
    
    # Create and return the operator
    return InsertTaskOperator(
        tugboat_ids=list(best_tugs),
        task_id=selected_task,
        positions=list(best_positions),
        start_time=best_start_time
    ), {}