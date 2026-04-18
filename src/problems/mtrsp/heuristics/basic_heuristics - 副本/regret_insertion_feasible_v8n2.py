from src.problems.mtrsp.components import Solution, InsertTaskOperator
import math

def regret_insertion_feasible_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-2 Insertion heuristic with full feasibility look-ahead.
    Ensures time window, planning horizon, fuel capacity, and horsepower constraints.
    """
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract problem parameters
    num_tugs = problem_state['num_tugboats']
    max_tugs_req = problem_state['task_max_tugs']
    min_hp = problem_state['task_min_horsepower']
    tw_low = problem_state['task_time_window_lower']
    tw_up = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    tg_hp = problem_state['tugboat_horsepower']
    tg_fuel_cap = problem_state['tugboat_fuel_capacity']
    tg_alpha = problem_state['tugboat_alpha']
    tg_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    num_tasks = problem_state['num_tasks']
    planning_horizon = problem_state['planning_horizon']

    task_regret_candidates = []

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        feasible_insertions = []
        
        # Strategy: Check single tugboat insertions
        # To handle collaborative tasks, a separate 'builder' would be needed, 
        # but for a standard operator, we ensure the assigned tug meets HP.
        for k in range(num_tugs):
            if tg_hp[k] < min_hp[t_idx]:
                continue
            
            route = current_sol.routes[k]
            
            # Try every insertion position
            for p in range(len(route) + 1):
                # 1. Check Time Feasibility for the inserted task and all downstream tasks
                temp_route = route[:p] + [task_id] + route[p:]
                
                # Simulation of the route to check all constraints
                curr_time = 0.0
                curr_loc = 0
                temp_start_times = {}
                route_feasible = True
                
                for node in temp_route:
                    # Travel from curr_loc to node entrance
                    travel_key = f"{curr_loc}_{node}"
                    arr_time = curr_time + time_matrix.get(travel_key, 0)
                    
                    # Start time at node entrance
                    s_time = max(arr_time, tw_low[node-1])
                    
                    # Check Time Window and Planning Horizon
                    if s_time > tw_up[node-1] or (s_time + serv_time[node-1]) > planning_horizon:
                        route_feasible = False
                        break
                    
                    temp_start_times[node] = s_time
                    curr_time = s_time + serv_time[node-1]
                    curr_loc = node # Position is now at node exit
                
                if not route_feasible:
                    continue
                
                # Check return to depot time
                final_return_key = f"{curr_loc}_{num_tasks + 1}"
                if curr_time + time_matrix.get(final_return_key, 0) > planning_horizon:
                    continue

                # 2. Fuel Capacity Check
                total_fuel = 0.0
                c_loc = 0
                c_time = 0.0
                for node in temp_route:
                    # Travel fuel
                    dist_time = time_matrix.get(f"{c_loc}_{node}", 0)
                    total_fuel += dist_time * tg_beta[k] * tg_hp[k]
                    # Service fuel
                    total_fuel += serv_time[node-1] * tg_alpha[k] * tg_hp[k]
                    
                    # Update state for next leg
                    s_time = temp_start_times[node]
                    c_time = s_time + serv_time[node-1]
                    c_loc = node
                
                # Final return fuel
                total_fuel += time_matrix.get(f"{c_loc}_{num_tasks+1}", 0) * tg_beta[k] * tg_hp[k]
                
                if total_fuel > tg_fuel_cap[k]:
                    continue

                # 3. Calculate Cost (Delta Fuel)
                # For simplicity in this heuristic, we use the total fuel of the modified route
                # minus the original fuel of the route.
                original_fuel = problem_state['get_tugboat_fuel_used'](k, current_sol)
                insertion_cost = total_fuel - original_fuel
                
                feasible_insertions.append({
                    'tug_id': k,
                    'pos': p,
                    'cost': insertion_cost,
                    'start_time': temp_start_times[task_id]
                })
        
        if feasible_insertions:
            feasible_insertions.sort(key=lambda x: x['cost'])
            best_cost = feasible_insertions[0]['cost']
            second_best = feasible_insertions[1]['cost'] if len(feasible_insertions) > 1 else best_cost + 2000.0
            
            task_regret_candidates.append({
                'task_id': task_id,
                'regret': second_best - best_cost,
                'best': feasible_insertions[0]
            })

    if not task_regret_candidates:
        return None, algorithm_data

    # Select task with highest regret
    task_regret_candidates.sort(key=lambda x: x['regret'], reverse=True)
    winner = task_regret_candidates[0]
    
    op = InsertTaskOperator(
        tugboat_ids=winner['best']['tug_id'],
        task_id=winner['task_id'],
        positions=winner['best']['pos'],
        start_time=winner['best']['start_time']
    )

    return op, algorithm_data