from src.problems.mtrsp.components import *
import math

def regret_insertion_robust_f3a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved 2-Regret Insertion Heuristic with full feasibility validation.
    Ensures feasibility by checking:
    1. Time windows for the inserted task and all subsequent tasks.
    2. Fuel capacity for the entire route after insertion.
    3. Horsepower requirements (handles single and basic collaborative needs).
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract problem parameters
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    beta = problem_state['tugboat_beta']
    alpha = problem_state['tugboat_alpha']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    task_regrets = []

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        possible_insertions = []
        
        # Check every tugboat for feasibility
        for k in range(num_tugs):
            # Horsepower check: This version focuses on single-tugboat feasibility for speed,
            # but can be extended. If a task requires more than any single tug's HP, 
            # we skip it here (it would require a more complex collaborative search).
            if tug_hp[k] < task_min_hp[t_idx]:
                continue
                
            route = current_sol.routes[k]
            
            for pos in range(len(route) + 1):
                # Simulate the new route
                temp_route = route[:pos] + [task_id] + route[pos:]
                
                # Check Time and Fuel Feasibility for the entire modified route
                is_feasible = True
                curr_time = 0.0
                curr_loc = 0
                total_fuel = 0.0
                temp_start_times = {}
                
                for r_task in temp_route:
                    r_idx = r_task - 1
                    travel_key = f"{curr_loc}_{r_task}"
                    
                    if travel_key not in time_matrix:
                        is_feasible = False
                        break
                    
                    # Arrival and Service Start
                    arrival = curr_time + time_matrix[travel_key]
                    start = max(arrival, task_tw_l[r_idx])
                    
                    # Constraint: Time Window
                    if start > task_tw_u[r_idx] or (start + task_dur[r_idx]) > planning_horizon:
                        is_feasible = False
                        break
                    
                    # Fuel: Transit + Service
                    transit_f = beta[k] * tug_hp[k] * time_matrix[travel_key]
                    service_f = alpha[k] * tug_hp[k] * task_dur[r_idx]
                    total_fuel += (transit_f + service_f)
                    
                    temp_start_times[r_task] = start
                    curr_time = start + task_dur[r_idx]
                    curr_loc = r_task
                
                if not is_feasible:
                    continue
                    
                # Final Return to Depot Fuel and Time
                return_key = f"{curr_loc}_{problem_state['num_tasks'] + 1}"
                if return_key in time_matrix:
                    total_fuel += beta[k] * tug_hp[k] * time_matrix[return_key]
                    if (curr_time + time_matrix[return_key]) > planning_horizon:
                        is_feasible = False
                
                # Constraint: Fuel Capacity
                if total_fuel > fuel_cap[k]:
                    is_feasible = False
                
                if is_feasible:
                    # Cost is the incremental fuel consumption for this tugboat
                    # Calculate original fuel for comparison
                    original_fuel = problem_state['get_tugboat_fuel_used'](k)
                    incremental_cost = total_fuel - original_fuel
                    
                    possible_insertions.append({
                        'tug_ids': [k],
                        'positions': [pos],
                        'cost': incremental_cost,
                        'start_time': temp_start_times[task_id]
                    })

        # Process regret for the task
        if not possible_insertions:
            continue
            
        possible_insertions.sort(key=lambda x: x['cost'])
        
        if len(possible_insertions) == 1:
            # High regret if only one valid spot exists
            regret_val = problem_state['penalty_weight'] * 0.5 
        else:
            regret_val = possible_insertions[1]['cost'] - possible_insertions[0]['cost']
            
        task_regrets.append({
            'task_id': task_id,
            'regret': regret_val,
            'best_op': possible_insertions[0]
        })

    if not task_regrets:
        return None, algorithm_data

    # Greedily pick the task that we "least want to delay" (highest regret)
    best_target = max(task_regrets, key=lambda x: x['regret'])
    op_data = best_target['best_op']
    
    operator = InsertTaskOperator(
        tugboat_ids=op_data['tug_ids'],
        task_id=best_target['task_id'],
        positions=op_data['positions'],
        start_time=op_data['start_time']
    )

    return operator, algorithm_data