from src.problems.mtrsp.components import *
import numpy as np

def regret_based_insertion_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Regret-2 Insertion Heuristic.
    Strategy: For each unassigned task, calculate the insertion cost for all tugboats.
    The 'regret' is the difference between the 2nd best insertion cost and the best insertion cost.
    The task with the maximum regret is selected for insertion.
    """
    
    # 1. Extract necessary state information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    
    task_candidates = []

    # 2. For each unassigned task, calculate best and second best insertion costs
    for task_id in unassigned_tasks:
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # We look for the best single tugboat that can satisfy the HP requirement
        # (Simplification for Regret-2 logic; multi-tug collab can be handled by 
        # treating the best 'combination' as the best cost, but here we focus on single-tug fit)
        feasible_costs = []
        
        for k in range(num_tugboats):
            # Constraint check: Horsepower
            if tug_hp[k] < required_hp:
                continue
            
            # Constraint check: Fuel & Time (via helper functions)
            tug_state = problem_state['get_tugboat_state'](k, current_sol)
            arrival_time = problem_state['compute_arrival_time'](k, task_id, current_sol)
            
            # Check Time Window
            a_s = problem_state['task_time_window_lower'][idx]
            b_s = problem_state['task_time_window_upper'][idx]
            service_time = problem_state['task_service_time'][idx]
            
            start_time = max(arrival_time, a_s)
            
            if start_time > b_s or (start_time + service_time) > problem_state['planning_horizon']:
                continue
                
            # Calculate fuel cost for this insertion at the end of the route
            # Cost = Travel Fuel to task + Service Fuel
            dist_key = f"{tug_state['current_location']}_{task_id}"
            travel_time = time_matrix.get(dist_key, 1e6)
            
            fuel_cost = (problem_state['tugboat_beta'][k] * tug_hp[k] * travel_time) + \
                        (problem_state['tugboat_alpha'][k] * tug_hp[k] * service_time)
            
            # Check if tugboat has enough fuel capacity
            current_fuel = problem_state['get_tugboat_fuel_used'](k, current_sol)
            # Add return to depot to check total feasibility
            return_key = f"{task_id}_{num_tasks + 1}" if 'num_tasks' in locals() else f"{task_id}_{problem_state['num_tasks']+1}"
            return_travel = time_matrix.get(return_key, 0)
            return_fuel = problem_state['tugboat_beta'][k] * tug_hp[k] * return_travel
            
            if current_fuel + fuel_cost + return_fuel <= problem_state['tugboat_fuel_capacity'][k]:
                feasible_costs.append({
                    'tugboat_id': k,
                    'cost': fuel_cost,
                    'start_time': start_time,
                    'pos': tug_state['num_tasks_assigned']
                })
        
        if not feasible_costs:
            continue
            
        # Sort costs to find best and second best
        feasible_costs.sort(key=lambda x: x['cost'])
        
        best = feasible_costs[0]
        # If no second best, we use a large penalty to prioritize this 'highly constrained' task
        regret = (feasible_costs[1]['cost'] - best['cost']) if len(feasible_costs) > 1 else 5000.0
        
        task_candidates.append({
            'task_id': task_id,
            'regret': regret,
            'best_tug': best['tugboat_id'],
            'best_start': best['start_time'],
            'best_pos': best['pos']
        })

    # 3. Choose task with maximum regret
    if not task_candidates:
        return None, algorithm_data
        
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_candidates[0]
    
    # 4. Return InsertTaskOperator
    operator = InsertTaskOperator(
        tugboat_ids=best_candidate['best_tug'],
        task_id=best_candidate['task_id'],
        positions=best_candidate['best_pos'],
        start_time=best_candidate['best_start']
    )
    
    # Update algorithm data for tracking
    algorithm_data['last_regret_value'] = best_candidate['regret']
    
    return operator, algorithm_data