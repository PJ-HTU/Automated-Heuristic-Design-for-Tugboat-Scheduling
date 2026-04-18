from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def spatial_temporal_regret_insertion_v2k4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Strategic heuristic using Regret-based task selection and Global Insertion.
    
    Strategy: "Spatial-Temporal Regret & Gap Filling"
    1. Evaluates both Append and Insert positions for all unassigned tasks.
    2. Calculates a regret score for tasks (cost difference between best and second-best feasibility).
    3. Prioritizes 'bottleneck' tasks that have limited feasible windows in the current fleet schedule.
    4. Optimizes for fleet synergy by minimizing horsepower over-provisioning.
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
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    current_sol = problem_state['current_solution']
    unassigned = get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    def evaluate_tugboat_for_task(kid, tid, pos=None):
        """Calculates feasibility and cost for a specific tugboat at a specific route position."""
        route = current_sol.routes[kid]
        idx = tid - 1
        
        # Determine arrival time and location
        if pos is None or pos == len(route): # Append case
            state = get_tugboat_state(kid, current_sol)
            loc_from = state['current_location']
            time_from = state['current_time']
            is_append = True
        else: # Insert case
            is_append = False
            if pos == 0:
                loc_from, time_from = 0, 0.0
            else:
                prev_task_id = route[pos-1]
                loc_from = prev_task_id
                time_from = current_sol.task_start_times[prev_task_id] + task_duration[prev_task_id-1]
        
        key_to = f"{loc_from}_{tid}" if loc_from != 0 else f"0_{tid}"
        travel_time = time_matrix.get(key_to, 0.0)
        arrival_time = time_from + travel_time
        start_time = max(arrival_time, task_tw_lower[idx])
        
        # Basic Feasibility
        if start_time > task_tw_upper[idx]:
            return None
        
        # If inserting, check if it breaks the next task in route
        if not is_append:
            next_task_id = route[pos]
            key_next = f"{tid}_{next_task_id}"
            next_arrival = start_time + task_duration[idx] + time_matrix.get(key_next, 0.0)
            if next_arrival > task_tw_upper[next_task_id-1] or next_arrival > current_sol.task_start_times[next_task_id]:
                return None

        # Fuel check (approximate)
        curr_fuel = get_tugboat_fuel_used(kid, current_sol)
        service_f = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[idx]
        # Transit fuel: to task + (if append) return to depot or (if insert) detour diff
        key_ret = f"{tid}_{num_tasks + 1}"
        transit_f = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + time_matrix.get(key_ret, 0.0))
        
        if curr_fuel + service_f + transit_f > tug_fuel_cap[kid]:
            return None
            
        return {'id': kid, 'start': start_time, 'hp': tug_hp[kid], 'pos': pos if pos is not None else len(route)}

    # 1. Evaluate all unassigned tasks for "Regret"
    task_options = []
    for tid in unassigned:
        feasible_combos = []
        # Check every tugboat and every possible position (Append + Insert)
        for kid in range(num_tugboats):
            # Try Append
            res = evaluate_tugboat_for_task(kid, tid)
            if res: feasible_combos.append(res)
            # Try Insert positions
            for p in range(len(current_sol.routes[kid])):
                res = evaluate_tugboat_for_task(kid, tid, p)
                if res: feasible_combos.append(res)
        
        if not feasible_combos:
            continue
            
        # Group tugboats to satisfy HP requirement for this task
        # We look for the "cheapest" valid group (min start time, min HP waste)
        feasible_combos.sort(key=lambda x: (x['start'], x['hp']))
        
        # Find best group
        best_group = []
        hp_sum = 0
        latest_start = 0
        for c in feasible_combos:
            if c['id'] not in [g['id'] for g in best_group]:
                best_group.append(c)
                hp_sum += c['hp']
                latest_start = max(latest_start, c['start'])
                if hp_sum >= task_min_hp[tid-1] and len(best_group) <= task_max_tugs[tid-1]:
                    # Check if this synchronized start time is still valid for all in group
                    if latest_start <= task_tw_upper[tid-1]:
                        task_options.append({
                            'tid': tid,
                            'group': best_group,
                            'start': latest_start,
                            'hp_waste': hp_sum - task_min_hp[tid-1],
                            'urgency': task_tw_upper[tid-1] - latest_start
                        })
                    break
    
    if not task_options:
        return None, algorithm_data

    # 2. Selection based on a hybrid Regret/Urgency Score
    # Tasks with low urgency and low hp_waste are prioritized
    task_options.sort(key=lambda x: (x['urgency'] * 0.7 + x['hp_waste'] * 0.3))
    
    best_pick = task_options[0]
    tids_in_group = [g['id'] for g in best_pick['group']]
    positions = [g['pos'] for g in best_pick['group']]
    
    # 3. Determine if we use Append or Insert based on positions
    is_pure_append = all(p == len(current_sol.routes[kid]) for p, kid in zip(positions, tids_in_group))
    
    if is_pure_append:
        return AppendTaskOperator(
            tugboat_ids=tids_in_group,
            task_id=best_pick['tid'],
            start_time=best_pick['start']
        ), algorithm_data
    else:
        return InsertTaskOperator(
            tugboat_ids=tids_in_group,
            task_id=best_pick['tid'],
            positions=positions,
            start_time=best_pick['start']
        ), algorithm_data