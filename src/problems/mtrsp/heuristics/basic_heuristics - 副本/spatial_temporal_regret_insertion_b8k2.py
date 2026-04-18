from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def spatial_temporal_regret_insertion_b8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Strategy: Spatial-Temporal Regret Insertion (STRI)
    1. Evaluates all unassigned tasks for potential insertion points in existing routes.
    2. Calculates a 'Regret' value for each task: the cost difference between the 
       best and second-best feasible insertion options.
    3. Uses a cost function that balances travel time, time window slack, and 
       horsepower utilization efficiency.
    4. Prioritizes tasks that have high regret to ensure critical tasks are scheduled 
       before their windows of opportunity close.
    """
    
    # Extract problem parameters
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
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    current_sol = problem_state['current_solution']
    
    unassigned = get_unassigned_tasks(current_sol)
    if not unassigned:
        return None, algorithm_data

    def get_insertion_cost(tid, kid, pos):
        """Calculates feasibility and cost of inserting task tid into tug kid at position pos."""
        idx = tid - 1
        route = current_sol.routes[kid]
        
        # Determine locations
        prev_node = route[pos-1] if pos > 0 else 0
        next_node = route[pos] if pos < len(route) else num_tasks + 1
        
        # Calculate travel times
        key_in = f"{prev_node}_{tid}" if prev_node != 0 else f"0_{tid}"
        key_out = f"{tid}_{next_node}"
        
        t_in = time_matrix.get(key_in, 999.0)
        t_out = time_matrix.get(key_out, 999.0)
        
        # Time Feasibility
        prev_finish = 0.0
        if pos > 0:
            prev_task = route[pos-1]
            prev_finish = current_sol.task_start_times[prev_task] + task_duration[prev_task-1]
        
        arrival = prev_finish + t_in
        start_time = max(arrival, task_tw_lower[idx])
        
        # Check window
        if start_time > task_tw_upper[idx]:
            return None, float('inf')
        
        # Check impact on subsequent tasks in the same route
        current_time = start_time + task_duration[idx] + t_out
        for i in range(pos, len(route)):
            following_tid = route[i]
            f_idx = following_tid - 1
            if current_time > task_tw_upper[f_idx]:
                return None, float('inf')
            current_time = max(current_time, task_tw_lower[f_idx]) + task_duration[f_idx] + \
                           time_matrix.get(f"{following_tid}_{route[i+1] if i+1 < len(route) else num_tasks+1}", 0)

        # Fuel check (approximation for the whole route)
        # For simplicity, we check if the added travel and service fits in remaining capacity
        added_travel = t_in + t_out - time_matrix.get(f"{prev_node}_{next_node}", 0)
        service_f = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[idx]
        transit_f = problem_state['tugboat_beta'][kid] * tug_hp[kid] * added_travel
        if get_tugboat_fuel_used(kid, current_sol) + service_f + transit_f > tug_fuel_cap[kid]:
            return None, float('inf')

        # Cost: Travel distance + Idle time + HP mismatch
        idle_time = max(0, task_tw_lower[idx] - arrival)
        hp_mismatch = tug_hp[kid] / (task_min_hp[idx] + 1) # Prefer smaller tugs for small HP tasks
        cost = t_in * 1.5 + idle_time * 1.0 + hp_mismatch * 0.5
        return start_time, cost

    task_regrets = []
    
    for tid in unassigned:
        feasible_insertions = []
        for kid in range(num_tugboats):
            # Try every position in the current route
            for pos in range(len(current_sol.routes[kid]) + 1):
                start_time, cost = get_insertion_cost(tid, kid, pos)
                if start_time is not None and cost != float('inf'):
                    feasible_insertions.append({
                        'kid': kid, 'pos': pos, 'start': start_time, 'cost': cost
                    })
        
        if not feasible_insertions:
            continue
            
        # Sort by cost
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        # Collaborative logic: if task needs more HP than the best tug provides
        best_opt = feasible_insertions[0]
        if tug_hp[best_opt['kid']] < task_min_hp[tid-1]:
            # Simple collaborative check: can we add a second tug at its best position?
            # (In a full regret model we'd check all combinations, but we keep it efficient)
            needed = task_min_hp[tid-1] - tug_hp[best_opt['kid']]
            second_tug = None
            for opt in feasible_insertions:
                if opt['kid'] != best_opt['kid'] and tug_hp[opt['kid']] >= needed:
                    second_tug = opt
                    break
            
            if second_tug:
                sync_start = max(best_opt['start'], second_tug['start'])
                if sync_start <= task_tw_upper[tid-1]:
                    combined_cost = best_opt['cost'] + second_tug['cost']
                    regret = 0 # Placeholder for collab regret
                    task_regrets.append((tid, regret, [best_opt, second_tug], sync_start))
            continue

        # Single tug regret
        regret = feasible_insertions[1]['cost'] - best_opt['cost'] if len(feasible_insertions) > 1 else best_opt['cost']
        task_regrets.append((tid, regret, [best_opt], best_opt['start']))

    if not task_regrets:
        return None, algorithm_data

    # Sort by regret descending (highest regret first)
    task_regrets.sort(key=lambda x: x[1], reverse=True)
    
    best_task_data = task_regrets[0]
    target_tid = best_task_data[0]
    opts = best_task_data[2]
    final_start = best_task_data[3]
    
    tugboat_ids = [o['kid'] for o in opts]
    positions = [o['pos'] for o in opts]
    
    # Return InsertTaskOperator (Append is a special case of Insert where pos = len)
    return InsertTaskOperator(
        tugboat_ids=tugboat_ids,
        task_id=target_tid,
        positions=positions,
        start_time=final_start
    ), algorithm_data