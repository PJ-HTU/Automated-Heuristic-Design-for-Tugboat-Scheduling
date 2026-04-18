from src.problems.mtrsp.components import *
import math

def regret_n_insertion_fixed_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a robust Regret-2 insertion strategy for MTRSP with full feasibility validation.
    
    Fixes:
    1. Recursive time propagation check for all subsequent tasks in a route.
    2. Fuel capacity verification for the entire modified route.
    3. Correct node indexing for depot return (num_tasks + 1).
    4. Basic support for horsepower requirements.
    """
    # 1. Data Extraction
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_max = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    depot_end = str(num_tasks + 1)

    regret_scores = []

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        min_hp_needed = task_min_hp[t_idx]
        feasible_insertions = []

        # Evaluate every tugboat capable of handling the task (or contributing to it)
        # For simplicity and feasibility, we focus on valid single-tugboat insertions
        for k in range(num_tugboats):
            if tug_hp[k] < min_hp_needed:
                continue
            
            route = current_sol.routes[k]
            hp_k = tug_hp[k]
            
            for pos in range(len(route) + 1):
                # Simulate the new route
                temp_route = route[:pos] + [task_id] + route[pos:]
                
                # Check Time and Fuel Feasibility
                curr_time = 0.0
                curr_loc = '0'
                total_fuel = 0.0
                route_feasible = True
                new_task_start_time = 0.0
                
                for r_task_id in temp_route:
                    r_idx = r_task_id - 1
                    travel_key = f"{curr_loc}_{r_task_id}"
                    
                    if travel_key not in time_matrix:
                        route_feasible = False
                        break
                    
                    travel_time = time_matrix[travel_key]
                    arrival_time = curr_time + travel_time
                    start_time = max(arrival_time, task_tw_lower[r_idx])
                    
                    # Constraint C7: Time Window
                    if start_time > task_tw_upper[r_idx]:
                        route_feasible = False
                        break
                    
                    # Fuel Calculation (Transit + Service)
                    total_fuel += beta[k] * hp_k * travel_time  # Transit
                    total_fuel += alpha[k] * hp_k * task_service_time[r_idx]  # Service
                    
                    if r_task_id == task_id:
                        new_task_start_time = start_time
                    
                    curr_time = start_time + task_service_time[r_idx]
                    curr_loc = str(r_task_id)
                
                if not route_feasible:
                    continue
                
                # Final leg: Return to Depot
                return_key = f"{curr_loc}_{depot_end}"
                if return_key in time_matrix:
                    total_fuel += beta[k] * hp_k * time_matrix[return_key]
                    # Constraint C8: Planning Horizon
                    if curr_time + time_matrix[return_key] > problem_state['planning_horizon']:
                        route_feasible = False
                else:
                    route_feasible = False
                
                # Constraint C11: Fuel Capacity
                if total_fuel > tug_fuel_max[k]:
                    route_feasible = False
                
                if route_feasible:
                    # Calculate cost delta: For simplicity, we use fuel consumption of the task + added transit
                    # Cost = (New Total Fuel) - (Current Tugboat Fuel)
                    current_fuel = problem_state.get('get_tugboat_fuel_used')(k)
                    cost_delta = total_fuel - current_fuel
                    
                    feasible_insertions.append({
                        'cost': cost_delta,
                        'tug_id': k,
                        'pos': pos,
                        'start_time': new_task_start_time
                    })

        # 3. Calculate Regret
        if not feasible_insertions:
            continue
            
        feasible_insertions.sort(key=lambda x: x['cost'])
        best_opt = feasible_insertions[0]
        
        if len(feasible_insertions) >= 2:
            regret = feasible_insertions[1]['cost'] - best_opt['cost']
        else:
            # If only one spot is feasible, this task is critical
            regret = 5000.0 
            
        regret_scores.append({
            'task_id': task_id,
            'regret': regret,
            'best_op': best_opt
        })

    # 4. Selection
    if not regret_scores:
        return None, algorithm_data
        
    # Pick task with highest regret to minimize future cost increases
    regret_scores.sort(key=lambda x: x['regret'], reverse=True)
    winner = regret_scores[0]
    op_data = winner['best_op']
    
    target_operator = InsertTaskOperator(
        tugboat_ids=op_data['tug_id'],
        task_id=winner['task_id'],
        positions=op_data['pos'],
        start_time=op_data['start_time']
    )

    return target_operator, algorithm_data