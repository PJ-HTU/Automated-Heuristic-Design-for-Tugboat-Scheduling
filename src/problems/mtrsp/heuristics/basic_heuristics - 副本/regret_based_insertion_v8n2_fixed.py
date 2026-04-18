from src.problems.mtrsp.components import *
import math

def regret_based_insertion_v8n2_fixed(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Regret-2 Insertion heuristic with robust feasibility checking.
    Ensures time window propagation, fuel capacity, and planning horizon constraints
    are satisfied for the entire route after insertion.
    """
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Cache frequently used data
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    
    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        h_req = problem_state['task_min_horsepower'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        t_s = problem_state['task_service_time'][idx]
        
        feasible_insertions = []

        for k_id in range(num_tugs):
            hp_k = problem_state['tugboat_horsepower'][k_id]
            # Simple check: can this tugboat contribute? 
            # (Heuristic simplification: focus on single-tugboat or primary tugboat)
            if hp_k < h_req:
                continue
            
            fuel_cap = problem_state['tugboat_fuel_capacity'][k_id]
            alpha = problem_state['tugboat_alpha'][k_id]
            beta = problem_state['tugboat_beta'][k_id]
            
            route = current_sol.routes[k_id]
            
            # Try every possible insertion position
            for pos in range(len(route) + 1):
                temp_route = route[:pos] + [task_id] + route[pos:]
                
                # --- Robust Feasibility Simulation ---
                curr_time = 0.0
                curr_loc = 0 # Depot
                total_fuel = 0.0
                route_feasible = True
                temp_start_times = {}

                for r_task in temp_route:
                    r_idx = r_task - 1
                    # Travel to task
                    travel_key = f"{curr_loc}_{r_task}"
                    travel_t = time_matrix.get(travel_key, 1e6)
                    arrival_t = curr_time + travel_t
                    
                    # Start time window check
                    start_t = max(arrival_t, problem_state['task_time_window_lower'][r_idx])
                    if start_t > problem_state['task_time_window_upper'][r_idx]:
                        route_feasible = False
                        break
                    
                    # Fuel consumption (Travel + Service)
                    service_t = problem_state['task_service_time'][r_idx]
                    total_fuel += (beta * hp_k * travel_t) + (alpha * hp_k * service_t)
                    
                    # Update state
                    curr_time = start_t + service_t
                    curr_loc = r_task
                    temp_start_times[r_task] = start_t
                
                if not route_feasible:
                    continue

                # Return to depot check
                return_key = f"{curr_loc}_{num_tasks_plus_1 := problem_state['num_tasks'] + 1}"
                return_t = time_matrix.get(return_key, 1e6)
                total_fuel += (beta * hp_k * return_t)
                
                if (curr_time + return_t > horizon) or (total_fuel > fuel_cap):
                    route_feasible = False
                
                if route_feasible:
                    # Cost defined as additional fuel compared to original route
                    # For regret, we use the absolute cost of this assignment
                    cost = total_fuel 
                    feasible_insertions.append({
                        'tug_id': k_id,
                        'pos': pos,
                        'start': temp_start_times[task_id],
                        'cost': cost
                    })
        
        if not feasible_insertions:
            continue
            
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        # Calculate Regret-2
        if len(feasible_insertions) >= 2:
            regret = feasible_insertions[1]['cost'] - feasible_insertions[0]['cost']
        else:
            # High regret value to prioritize tasks with only one feasible spot
            regret = 10000.0 
            
        task_regrets.append({
            'task_id': task_id,
            'regret': regret,
            'best': feasible_insertions[0]
        })

    if not task_regrets:
        return None, algorithm_data

    # Select task with MAX regret to minimize future cost penalties
    best_candidate = max(task_regrets, key=lambda x: x['regret'])
    
    op = InsertTaskOperator(
        tugboat_ids=best_candidate['best']['tug_id'],
        task_id=best_candidate['task_id'],
        positions=best_candidate['best']['pos'],
        start_time=best_candidate['best']['start']
    )

    return op, algorithm_data