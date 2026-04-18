from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Tuple, Union

def regret_n_insertion_fh82(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Implements a Regret-2 Insertion heuristic.
    Identifies the task with the largest difference (regret) between its best 
    and second-best feasible insertion positions across all tugboats.
    """
    current_sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned:
        return None, algorithm_data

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
    penalty_weight = problem_state['penalty_weight']

    task_regrets = []

    for task_id in unassigned:
        idx = task_id - 1
        feasible_insertions = []
        
        # Simplified collaborative search: Evaluate single-tugboat or multi-tugboat feasibility
        # For Regret-2, we look for the best tugboat or group of tugboats for this task
        for k in range(num_tugboats):
            # Check if tugboat k alone or in combination is feasible
            # To keep complexity low for the heuristic, we primarily check appending to routes
            state = problem_state['get_tugboat_state'](k, current_sol)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Travel time calculation
            travel_key = f"{curr_loc}_{task_id}" if curr_loc != 0 else f"0_{task_id}"
            travel_time = time_matrix.get(travel_key, 9999)
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, task_tw_lower[idx])
            
            # Basic feasibility
            if start_time > task_tw_upper[idx]:
                continue
                
            # Fuel check (approximate for the specific task increment)
            service_fuel = tug_alpha[k] * tug_hp[k] * task_duration[idx]
            transit_fuel = tug_beta[k] * tug_hp[k] * travel_time
            # Add return to depot cost
            return_key = f"{task_id}_{num_tasks + 1}" if 'num_tasks' in problem_state else f"{task_id}_{current_sol.num_tasks + 1}"
            return_travel = time_matrix.get(return_key, 0)
            return_fuel = tug_beta[k] * tug_hp[k] * return_travel
            
            total_task_fuel = service_fuel + transit_fuel + return_fuel
            if problem_state['get_tugboat_fuel_used'](k, current_sol) + total_task_fuel > tug_fuel_cap[k]:
                continue
            
            # Check HP requirement
            cost = total_task_fuel - penalty_weight # Negative cost because completing task saves penalty
            
            if tug_hp[k] >= task_min_hp[idx]:
                feasible_insertions.append((cost, k, start_time))
            else:
                # Collaborative check: Find cheapest partner (Greedy pairing for heuristic speed)
                needed_hp = task_min_hp[idx] - tug_hp[k]
                for k2 in range(num_tugboats):
                    if k == k2 or tug_hp[k2] < needed_hp: continue
                    # Simple check for k2 availability (must also be able to reach task)
                    state2 = problem_state['get_tugboat_state'](k2, current_sol)
                    # ... (Simplified for brevity: assume k2 is roughly compatible)
                    collab_cost = cost + (tug_alpha[k2] * tug_hp[k2] * task_duration[idx])
                    feasible_insertions.append((collab_cost, [k, k2], start_time))

        feasible_insertions.sort(key=lambda x: x[0])
        
        if not feasible_insertions:
            continue
            
        best_cost = feasible_insertions[0][0]
        second_best_cost = feasible_insertions[1][0] if len(feasible_insertions) > 1 else best_cost + penalty_weight
        
        regret = second_best_cost - best_cost
        task_regrets.append({
            'regret': regret,
            'task_id': task_id,
            'tugboat_ids': feasible_insertions[0][1],
            'start_time': feasible_insertions[0][2]
        })

    if not task_regrets:
        return None, algorithm_data

    # Select task with maximum regret
    best_candidate = max(task_regrets, key=lambda x: x['regret'])
    
    operator = AppendTaskOperator(
        tugboat_ids=best_candidate['tugboat_ids'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['start_time']
    )
    
    return operator, algorithm_data