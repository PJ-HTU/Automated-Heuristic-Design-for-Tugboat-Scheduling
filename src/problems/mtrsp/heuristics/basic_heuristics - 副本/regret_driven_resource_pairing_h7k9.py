from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def regret_driven_resource_pairing_h7k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Regret-Driven Resource Pairing Heuristic.
    
    Strategy:
    1. Regret Analysis: Instead of just urgency, it calculates the 'cost of not 
       scheduling' a task now by comparing the best and second-best tugboat groups.
    2. Collaborative Pairing: Specifically targets tasks requiring multiple tugboats 
       by evaluating the joint arrival times and fuel efficiency of tugboat pairs.
    3. Global Bottleneck Identification: Prioritizes tasks that have the fewest 
       available tugboat combinations.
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
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    current_sol = problem_state['current_solution']
    unassigned = get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    task_assignment_options = []

    for tid in unassigned:
        idx = tid - 1
        min_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Find all feasible individual tugboats for this task
        feasible_tugs = []
        for kid in range(num_tugboats):
            arr_time = compute_arrival_time(kid, tid, current_sol)
            earliest_start = max(arr_time, task_tw_lower[idx])
            
            # Basic Time Feasibility
            if earliest_start > task_tw_upper[idx]:
                continue
                
            # Return to depot check
            finish_time = earliest_start + task_duration[idx]
            return_key = f"{tid}_{num_tasks + 1}"
            return_time = time_matrix.get(return_key, 0)
            if finish_time + return_time > planning_horizon:
                continue
                
            # Fuel Feasibility
            state = get_tugboat_state(kid, current_sol)
            loc_from = state['current_location']
            key_to = f"{loc_from}_{tid}" if loc_from != 0 else f"0_{tid}"
            travel_to_time = time_matrix.get(key_to, 0)
            
            fuel_used = get_tugboat_fuel_used(kid, current_sol)
            fuel_needed = (tug_beta[kid] * tug_hp[kid] * (travel_to_time + return_time)) + \
                          (tug_alpha[kid] * tug_hp[kid] * task_duration[idx])
            
            if fuel_used + fuel_needed <= tug_fuel_cap[kid]:
                # Cost metric: Weighted sum of start time and HP efficiency
                cost = earliest_start * 1.5 + (tug_hp[kid] / min_hp)
                feasible_tugs.append({'id': kid, 'cost': cost, 'hp': tug_hp[kid], 'arrival': arr_time})
        
        if not feasible_tugs:
            continue

        # Sort feasible tugs by cost
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        # Build potential "Groups" (subsets of tugboats) to satisfy HP
        possible_groups = []
        
        # Option A: Single tugboat if possible
        for ft in feasible_tugs:
            if ft['hp'] >= min_hp:
                possible_groups.append({
                    'tugs': [ft['id']],
                    'total_cost': ft['cost'],
                    'start_time': max(ft['arrival'], task_tw_lower[idx])
                })
        
        # Option B: Pairs of tugboats (Collaborative)
        if max_tugs >= 2:
            for i in range(len(feasible_tugs)):
                for j in range(i + 1, len(feasible_tugs)):
                    t1, t2 = feasible_tugs[i], feasible_tugs[j]
                    if t1['hp'] + t2['hp'] >= min_hp:
                        sync_start = max(t1['arrival'], t2['arrival'], task_tw_lower[idx])
                        if sync_start <= task_tw_upper[idx]:
                            possible_groups.append({
                                'tugs': [t1['id'], t2['id']],
                                'total_cost': (t1['cost'] + t2['cost']) * 0.9, # Bonus for finding a pair
                                'start_time': sync_start
                            })
        
        if not possible_groups:
            continue
            
        possible_groups.sort(key=lambda x: x['total_cost'])
        
        # Calculate Regret: Difference between best and second best group cost
        best_cost = possible_groups[0]['total_cost']
        regret = (possible_groups[1]['total_cost'] - best_cost) if len(possible_groups) > 1 else 500.0
        
        # Store task with its best group and regret
        task_assignment_options.append({
            'task_id': tid,
            'best_group': possible_groups[0],
            'regret': regret,
            'urgency': task_tw_upper[idx]
        })

    if not task_assignment_options:
        return None, algorithm_data

    # Priority: High Regret first, then Urgency (earliest deadline)
    task_assignment_options.sort(key=lambda x: (-x['regret'], x['urgency']))
    
    best_option = task_assignment_options[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_option['best_group']['tugs'],
        task_id=best_option['task_id'],
        start_time=float(best_option['best_group']['start_time'])
    ), algorithm_data