from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def robust_regret_insertion_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Strategy: Robust Spatial-Temporal Regret Insertion.
    1. Performs full route re-validation (time and fuel) for every insertion candidate.
    2. Accounts for return-to-depot constraints and planning horizon limits.
    3. Uses a regret-based priority to schedule tasks with limited feasible windows.
    4. Ensures collaborative requirements (HP and max tugs) are strictly met.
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
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    
    unassigned = get_unassigned_tasks(current_sol)
    if not unassigned:
        return None, algorithm_data

    def validate_route_full(route, kid, insert_tid=None, insert_pos=None, insert_start=None):
        """
        Simulates the entire route for tugboat kid to ensure time and fuel feasibility.
        If insert_tid is provided, simulates the route with that task inserted.
        """
        temp_route = list(route)
        if insert_tid is not None:
            temp_route.insert(insert_pos, insert_tid)
        
        if not temp_route:
            return True, 0.0, 0.0

        curr_time = 0.0
        curr_loc = 0
        total_fuel = 0.0
        
        hp_k = tug_hp[kid]
        alpha = problem_state['tugboat_alpha'][kid]
        beta = problem_state['tugboat_beta'][kid]

        for tid in temp_route:
            idx = tid - 1
            # Travel to task
            travel_key = f"{curr_loc}_{tid}"
            t_travel = time_matrix.get(travel_key, 999.0)
            arrival = curr_time + t_travel
            
            # Determine start time
            # For the specific task we are inserting, we must respect the proposed sync start
            if tid == insert_tid:
                start_time = max(arrival, task_tw_lower[idx], insert_start)
            else:
                # For existing tasks, we use their existing start time or the earliest feasible
                # To be conservative and maintain feasibility of others, we try to keep original starts
                orig_start = current_sol.task_start_times.get(tid, 0.0)
                start_time = max(arrival, task_tw_lower[idx], orig_start)
            
            # Time Window Check
            if start_time > task_tw_upper[idx]:
                return False, 0, 0
            
            # Fuel: Travel
            total_fuel += beta * hp_k * t_travel
            # Fuel: Service
            total_fuel += alpha * hp_k * task_duration[idx]
            
            # Update state
            curr_time = start_time + task_duration[idx]
            curr_loc = tid

        # Return to Depot check
        return_key = f"{curr_loc}_{num_tasks + 1}"
        t_return = time_matrix.get(return_key, 999.0)
        total_fuel += beta * hp_k * t_return
        curr_time += t_return

        # Final constraints
        if curr_time > planning_horizon or total_fuel > tug_fuel_cap[kid]:
            return False, 0, 0
            
        return True, curr_time, total_fuel

    task_candidates = []
    
    for tid in unassigned:
        idx = tid - 1
        feasible_options = []
        
        # 1. Evaluate all single-tugboat insertions
        for kid in range(num_tugboats):
            if tug_hp[kid] < task_min_hp[idx]:
                continue
                
            for pos in range(len(current_sol.routes[kid]) + 1):
                # Estimate earliest possible start at this position
                prev_task = current_sol.routes[kid][pos-1] if pos > 0 else 0
                prev_finish = (current_sol.task_start_times[prev_task] + task_duration[prev_task-1]) if pos > 0 else 0.0
                travel_time = time_matrix.get(f"{prev_task}_{tid}", 999.0)
                est_start = max(prev_finish + travel_time, task_tw_lower[idx])
                
                if est_start <= task_tw_upper[idx]:
                    is_valid, _, _ = validate_route_full(current_sol.routes[kid], kid, tid, pos, est_start)
                    if is_valid:
                        # Cost: travel time + slack consumption
                        cost = travel_time + (est_start - task_tw_lower[idx]) * 0.5
                        feasible_options.append({'kids': [kid], 'poss': [pos], 'start': est_start, 'cost': cost})

        # 2. Evaluate collaborative insertions (if needed or if single fails)
        if task_max_tugs[idx] > 1 and len(feasible_options) < 2:
            # Simple pair-wise search for efficiency
            for k1 in range(num_tugboats):
                for k2 in range(k1 + 1, num_tugboats):
                    if tug_hp[k1] + tug_hp[k2] < task_min_hp[idx]:
                        continue
                    
                    # Try best positions for both
                    for p1 in range(len(current_sol.routes[k1]) + 1):
                        for p2 in range(len(current_sol.routes[k2]) + 1):
                            # Calculate sync start
                            prev1 = current_sol.routes[k1][p1-1] if p1 > 0 else 0
                            prev2 = current_sol.routes[k2][p2-1] if p2 > 0 else 0
                            fin1 = (current_sol.task_start_times[prev1] + task_duration[prev1-1]) if p1 > 0 else 0
                            fin2 = (current_sol.task_start_times[prev2] + task_duration[prev2-1]) if p2 > 0 else 0
                            s1 = fin1 + time_matrix.get(f"{prev1}_{tid}", 999.0)
                            s2 = fin2 + time_matrix.get(f"{prev2}_{tid}", 999.0)
                            sync_start = max(s1, s2, task_tw_lower[idx])
                            
                            if sync_start <= task_tw_upper[idx]:
                                v1, _, _ = validate_route_full(current_sol.routes[k1], k1, tid, p1, sync_start)
                                v2, _, _ = validate_route_full(current_sol.routes[k2], k2, tid, p2, sync_start)
                                if v1 and v2:
                                    cost = (sync_start - task_tw_lower[idx]) + 10.0 # Penalty for using 2 tugs
                                    feasible_options.append({'kids': [k1, k2], 'poss': [p1, p2], 'start': sync_start, 'cost': cost})

        if not feasible_options:
            continue
            
        feasible_options.sort(key=lambda x: x['cost'])
        best = feasible_options[0]
        # Regret is the difference to the second best option
        regret = feasible_options[1]['cost'] - best['cost'] if len(feasible_options) > 1 else 0.0
        task_candidates.append((tid, regret, best))

    if not task_candidates:
        return None, algorithm_data

    # Select task with highest regret (most constrained)
    task_candidates.sort(key=lambda x: x[1], reverse=True)
    best_candidate = task_candidates[0]
    
    target_tid = best_candidate[0]
    best_opt = best_candidate[2]
    
    return InsertTaskOperator(
        tugboat_ids=best_opt['kids'],
        task_id=target_tid,
        positions=best_opt['poss'],
        start_time=best_opt['start']
    ), algorithm_data