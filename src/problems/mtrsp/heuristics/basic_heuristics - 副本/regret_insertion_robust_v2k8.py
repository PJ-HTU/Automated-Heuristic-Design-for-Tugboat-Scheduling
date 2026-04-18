from src.problems.mtrsp.components import *
import math

def regret_insertion_robust_v2k8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Robust Regret-2 Insertion Heuristic.
    Fixes feasibility by validating the entire route impact (time and fuel) 
    after insertion and ensuring horsepower requirements are met.
    """
    current_sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned:
        return None, algorithm_data

    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_service_time = problem_state['task_service_time']
    task_tw_low = problem_state['task_time_window_lower']
    task_tw_high = problem_state['task_time_window_upper']
    planning_horizon = problem_state['planning_horizon']
    big_M = problem_state['big_M']

    task_regret_scores = []

    for task_id in unassigned:
        min_hp = problem_state['task_min_horsepower'][task_id - 1]
        service_t = task_service_time[task_id - 1]
        tw_low = task_tw_low[task_id - 1]
        tw_high = task_tw_high[task_id - 1]
        
        feasible_options = []

        for k in range(num_tugs):
            hp_k = problem_state['tugboat_horsepower'][k]
            # (C2) Check if this tugboat alone can handle the horsepower
            # (Note: Multi-tugboat insertion logic is significantly more complex, 
            # so we focus on finding the best feasible single-tug assignment).
            if hp_k < min_hp:
                continue
                
            route = current_sol.routes[k]
            
            for pos in range(len(route) + 1):
                # 1. Calculate Start Time for the new task
                if pos == 0:
                    prev_loc = 0
                    prev_finish_time = 0.0
                else:
                    prev_task = route[pos-1]
                    prev_finish_time = current_sol.task_start_times[prev_task] + task_service_time[prev_task-1]
                    prev_loc = prev_task
                
                travel_to_task = time_matrix.get(f"{prev_loc}_{task_id}", big_M)
                arrival_at_task = prev_finish_time + travel_to_task
                curr_start_time = max(arrival_at_task, tw_low)
                
                # Check feasibility of the inserted task itself
                if curr_start_time > tw_high or (curr_start_time + service_t) > planning_horizon:
                    continue

                # 2. Check Feasibility of Subsequent Tasks (Time Propagation)
                feasible_route_time = True
                last_finish = curr_start_time + service_t
                last_loc = task_id
                
                # Temp storage for updated times if we were to insert
                for i in range(pos, len(route)):
                    nxt_task = route[i]
                    travel_nxt = time_matrix.get(f"{last_loc}_{nxt_task}", big_M)
                    nxt_arrival = last_finish + travel_nxt
                    nxt_start = max(nxt_arrival, task_tw_low[nxt_task-1])
                    
                    if nxt_start > task_tw_high[nxt_task-1] or (nxt_start + task_service_time[nxt_task-1]) > planning_horizon:
                        feasible_route_time = False
                        break
                    last_finish = nxt_start + task_service_time[nxt_task-1]
                    last_loc = nxt_task
                
                if not feasible_route_time:
                    continue

                # 3. Check Fuel Capacity (Full Route Validation)
                # Calculate total fuel: Travel Depot->T1->...->New->...->Tn->Depot + Service Fuel
                total_fuel = 0.0
                temp_route = route[:pos] + [task_id] + route[pos:]
                
                curr_loc = 0
                for r_task in temp_route:
                    # Travel to task
                    dist_time = time_matrix.get(f"{curr_loc}_{r_task}", big_M)
                    total_fuel += problem_state['tugboat_beta'][k] * hp_k * dist_time
                    # Service fuel
                    total_fuel += problem_state['tugboat_alpha'][k] * hp_k * task_service_time[r_task-1]
                    curr_loc = r_task
                
                # Travel back to depot
                dist_to_depot = time_matrix.get(f"{curr_loc}_{problem_state['num_tasks']+1}", big_M)
                total_fuel += problem_state['tugboat_beta'][k] * hp_k * dist_to_depot
                
                if total_fuel > problem_state['tugboat_fuel_capacity'][k]:
                    continue

                # If all checks pass, calculate incremental cost for regret
                # We use total fuel as the cost metric
                feasible_options.append({
                    'tugboat_id': k,
                    'position': pos,
                    'start_time': curr_start_time,
                    'cost': total_fuel
                })

        if not feasible_options:
            continue
            
        feasible_options.sort(key=lambda x: x['cost'])
        
        best_cost = feasible_options[0]['cost']
        # Regret-2: Difference between best and second best
        if len(feasible_options) > 1:
            regret = feasible_options[1]['cost'] - best_cost
        else:
            # If only one feasible position exists, it's highly critical
            regret = 2000.0 
            
        task_regret_scores.append({
            'task_id': task_id,
            'regret': regret,
            'best_option': feasible_options[0]
        })

    if not task_regret_scores:
        return None, algorithm_data

    # Maximize regret to pick the most "constrained" task
    task_regret_scores.sort(key=lambda x: x['regret'], reverse=True)
    winner = task_regret_scores[0]
    opt = winner['best_option']

    return InsertTaskOperator(
        tugboat_ids=[opt['tugboat_id']],
        task_id=winner['task_id'],
        positions=[opt['position']],
        start_time=opt['start_time']
    ), algorithm_data