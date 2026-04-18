from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Tuple, Union

def regret_insertion_robust_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator], dict]:
    """
    Robust Regret-based insertion heuristic.
    Calculates k-regret while strictly enforcing fuel capacity, planning horizon, 
    and collaborative time window constraints.
    """
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugs = problem_state['num_tugboats']
    tug_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    
    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs_req = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        dur = problem_state['task_service_time'][idx]
        
        valid_tug_options = []

        for k in range(num_tugs):
            tug_state = problem_state['get_tugboat_state'](k, current_sol)
            curr_loc = tug_state['current_location']
            curr_time = tug_state['current_time']
            
            # 1. Time Feasibility (Arrival)
            travel_key = f"{curr_loc}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            arrival_time = curr_time + travel_time
            earliest_start_for_k = max(arrival_time, a_s)
            
            if earliest_start_for_k > b_s:
                continue
                
            # 2. Planning Horizon & Return-to-Depot Feasibility
            # Must be able to finish task and return to depot (node num_tasks + 1)
            return_key = f"{task_id}_{problem_state['num_tasks'] + 1}"
            return_travel_time = time_matrix.get(return_key, 1e6)
            if earliest_start_for_k + dur + return_travel_time > horizon:
                continue
                
            # 3. Fuel Capacity Feasibility
            # Current fuel used + travel to task + service + return to depot
            fuel_used_so_far = problem_state['get_tugboat_fuel_used'](k, current_sol)
            travel_fuel = problem_state['tugboat_beta'][k] * tug_hp[k] * travel_time
            service_fuel = problem_state['tugboat_alpha'][k] * tug_hp[k] * dur
            return_fuel = problem_state['tugboat_beta'][k] * tug_hp[k] * return_travel_time
            
            # Note: We subtract the fuel already calculated for returning from the previous 'last' task
            # because the tugboat is now extended. But get_tugboat_fuel_used includes return from current last.
            # To be safe and efficient, we estimate total path:
            total_projected_fuel = fuel_used_so_far + travel_fuel + service_fuel + return_fuel
            
            if total_projected_fuel > problem_state['tugboat_fuel_capacity'][k]:
                continue

            valid_tug_options.append({
                'tug_id': k,
                'earliest_start': earliest_start_for_k,
                'cost': travel_fuel + service_fuel,
                'hp': tug_hp[k]
            })

        if not valid_tug_options:
            continue

        # Sort tugs by cost to find the best collaborative set
        valid_tug_options.sort(key=lambda x: x['cost'])
        
        feasible_sets = []
        # Greedy search for the best and second-best tugboat combinations
        for i in range(len(valid_tug_options)):
            current_set_tugs = []
            current_set_hp = 0
            current_set_cost = 0
            current_set_start = 0
            
            # Try building a set starting with the i-th best tug
            for j in range(i, len(valid_tug_options)):
                opt = valid_tug_options[j]
                if len(current_set_tugs) < max_tugs_req:
                    current_set_tugs.append(opt['tug_id'])
                    current_set_hp += opt['hp']
                    current_set_cost += opt['cost']
                    current_set_start = max(current_set_start, opt['earliest_start'])
                    
                    if current_set_hp >= min_hp:
                        feasible_sets.append({
                            'tug_ids': list(current_set_tugs),
                            'cost': current_set_cost,
                            'start_time': current_set_start
                        })
                        break
            if len(feasible_sets) >= 2:
                break

        if feasible_sets:
            best_set = feasible_sets[0]
            # Calculate regret (difference between best and second best cost)
            regret_val = (feasible_sets[1]['cost'] - best_set['cost']) if len(feasible_sets) > 1 else (best_set['cost'] * 0.5)
            
            task_regrets.append({
                'task_id': task_id,
                'tug_ids': best_set['tug_ids'],
                'start_time': best_set['start_time'],
                'regret': regret_val
            })

    if not task_regrets:
        return None, algorithm_data

    # Select task with maximum regret to minimize future cost spikes
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    winner = task_regrets[0]

    return AppendTaskOperator(
        tugboat_ids=winner['tug_ids'],
        task_id=winner['task_id'],
        start_time=winner['start_time']
    ), algorithm_data