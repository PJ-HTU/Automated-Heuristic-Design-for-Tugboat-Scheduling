from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_collaborative_efficiency_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Instance #31 analysis suggests a high density of tasks where standard greedy approaches
    often fail to account for the 'synergy' between tugboats of different horsepower.
    This heuristic focuses on:
    1. Identifying unassigned tasks with high horsepower requirements (H_s^min).
    2. Calculation of 'Efficiency Score' which balances travel time, time window urgency,
       and the minimization of 'wasted' horsepower (excess over H_s^min).
    3. Specifically targeting collaborative assignments for tasks that cannot be served 
       by a single tugboat but can be served by a pair of complementary tugboats.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper: get current state for all tugboats
    tugboat_states = []
    for k in range(num_tugboats):
        tugboat_states.append(problem_state['get_tugboat_state'](k))

    best_candidate = None
    max_score = -float('inf')

    # Iterate through unassigned tasks to find the most 'efficient' next step
    for task_id in unassigned_tasks:
        idx = task_id - 1
        h_req = problem_state['task_min_horsepower'][idx]
        gamma_s = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        t_s = problem_state['task_service_time'][idx]
        
        # Strategy: Find the best set of 1 or 2 tugboats (common for Instance 31's scale)
        # Check single tugboat first
        for k in range(num_tugboats):
            hp_k = problem_state['tugboat_horsepower'][k]
            if hp_k >= h_req:
                arrival_time = problem_state['compute_arrival_time'](k, task_id)
                start_time = max(a_s, arrival_time)
                
                if start_time <= b_s and (start_time + t_s) <= problem_state['planning_horizon']:
                    # Feasibility check for fuel
                    fuel_used = problem_state['get_tugboat_fuel_used'](k)
                    # Simple heuristic fuel check (approximation)
                    if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                        # Scoring: Urgency (+) + Low Travel (-) + HP Efficiency (-)
                        urgency = 1.0 / (b_s - a_s + 0.1)
                        hp_waste = hp_k - h_req
                        travel_time = arrival_time - tugboat_states[k]['current_time']
                        
                        score = (urgency * 50.0) - (travel_time * 10.0) - (hp_waste * 0.01)
                        
                        if score > max_score:
                            max_score = score
                            best_candidate = AppendTaskOperator(tugboat_ids=k, task_id=task_id, start_time=start_time)

        # Check collaborative pair (if allowed)
        if gamma_s >= 2:
            for k1 in range(num_tugboats):
                for k2 in range(k1 + 1, num_tugboats):
                    hp_total = problem_state['tugboat_horsepower'][k1] + problem_state['tugboat_horsepower'][k2]
                    if hp_total >= h_req:
                        arr1 = problem_state['compute_arrival_time'](k1, task_id)
                        arr2 = problem_state['compute_arrival_time'](k2, task_id)
                        start_time = max(a_s, arr1, arr2)
                        
                        if start_time <= b_s and (start_time + t_s) <= problem_state['planning_horizon']:
                            hp_waste = hp_total - h_req
                            travel_sum = (arr1 - tugboat_states[k1]['current_time']) + (arr2 - tugboat_states[k2]['current_time'])
                            urgency = 1.0 / (b_s - a_s + 0.1)
                            
                            # Collaborative assignments are penalized slightly for resource usage but rewarded for solving hard tasks
                            score = (urgency * 60.0) - (travel_sum * 8.0) - (hp_waste * 0.005) + 5.0
                            
                            if score > max_score:
                                max_score = score
                                best_candidate = AppendTaskOperator(tugboat_ids=[k1, k2], task_id=task_id, start_time=start_time)

    # Update algorithm_data with tracking if needed
    if "specialized_count" not in algorithm_data:
        algorithm_data["specialized_count"] = 0
    
    if best_candidate:
        algorithm_data["specialized_count"] += 1
        return best_candidate, algorithm_data
    
    return None, algorithm_data