from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def flexi_fleet_regret_v8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Flexi-Fleet Regret-based Heuristic (FFRH).
    
    1. Regret Analysis: Identifies tasks that have limited "good" assignment options.
    2. Minimal Satisficing Fleet: Prioritizes HP efficiency to preserve fleet flexibility.
    3. Spatial-Temporal Coupling: Balances arrival times with future positioning.
    """
    
    # Extract problem information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    current_sol = problem_state['current_solution']
    
    unassigned = get_unassigned(current_sol)
    if not unassigned:
        return None, algorithm_data

    task_evaluations = []

    for tid in unassigned:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Find all feasible tugboats for this specific task
        feasible_tugs = []
        for kid in range(num_tugboats):
            arr = compute_arrival(kid, tid, current_sol)
            earliest_start = max(arr, task_tw_lower[t_idx])
            
            if earliest_start <= task_tw_upper[t_idx]:
                state = get_tugboat_state(kid, current_sol)
                loc_from = state['current_location']
                key_to = f"{loc_from}_{tid}" if loc_from != 0 else f"0_{tid}"
                travel_time = time_matrix.get(key_to, 0)
                return_dist = time_matrix.get(f"{tid}_{num_tasks + 1}", 0)
                
                # Fuel feasibility check
                service_fuel = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[t_idx]
                transit_fuel = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_dist)
                
                if get_fuel_used(kid, current_sol) + service_fuel + transit_fuel <= tug_fuel_cap[kid]:
                    feasible_tugs.append({
                        'id': kid,
                        'arrival': arr,
                        'start': earliest_start,
                        'hp': tug_hp[kid],
                        'efficiency': problem_state['tugboat_alpha'][kid] * tug_hp[kid]
                    })
        
        if not feasible_tugs:
            continue

        # Try to find multiple fleet combinations to calculate regret
        # Sort by start time and HP efficiency
        feasible_tugs.sort(key=lambda x: (x['start'], x['hp']))
        
        possible_fleets = []
        # Greedy construction of potential fleets (sliding window approach)
        for i in range(len(feasible_tugs)):
            current_fleet = []
            fleet_hp = 0
            latest_arr = 0
            
            for j in range(i, len(feasible_tugs)):
                t_info = feasible_tugs[j]
                current_fleet.append(t_info['id'])
                fleet_hp += t_info['hp']
                latest_arr = max(latest_arr, t_info['start'])
                
                if fleet_hp >= req_hp:
                    if len(current_fleet) <= max_t:
                        # Valid fleet found
                        cost = latest_arr * 1.2 + (len(current_fleet) * 0.5) # Prefer fewer tugs
                        possible_fleets.append({
                            'tugs': current_fleet,
                            'start': latest_arr,
                            'cost': cost
                        })
                    break
        
        if possible_fleets:
            possible_fleets.sort(key=lambda x: x['cost'])
            best_fleet = possible_fleets[0]
            # Calculate regret: difference between best and second best fleet cost
            regret = possible_fleets[1]['cost'] - best_fleet['cost'] if len(possible_fleets) > 1 else 50.0
            
            # Urgency factor: how close is the best start to the deadline
            urgency = 1.0 - (task_tw_upper[t_idx] - best_fleet['start']) / planning_horizon
            
            task_evaluations.append({
                'tid': tid,
                'fleet': best_fleet['tugs'],
                'start': best_fleet['start'],
                'regret_score': regret + (urgency * 10.0) # High regret and high urgency prioritized
            })

    if not task_evaluations:
        return None, algorithm_data

    # Select task with the highest regret/urgency score
    task_evaluations.sort(key=lambda x: x['regret_score'], reverse=True)
    best_choice = task_evaluations[0]

    return AppendTaskOperator(
        tugboat_ids=best_choice['fleet'],
        task_id=best_choice['tid'],
        start_time=float(best_choice['start'])
    ), algorithm_data