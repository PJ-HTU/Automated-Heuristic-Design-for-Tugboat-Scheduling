from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatio_temporal_entropy_assisted_matching_v3k8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    STEAM: Spatio-Temporal Entropy Assisted Matching.
    
    This heuristic prioritizes tasks based on a spatio-temporal density metric (entropy)
    and assigns tugboat groups using a regret-based logic to preserve flexible resources
    for future constrained tasks.
    """
    
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract Problem Parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 1. Calculate Spatio-Temporal Entropy for Unassigned Tasks
    # Higher entropy means the task is in a crowded time/space window
    task_priorities = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        
        # Count overlapping tasks in time
        overlaps = 0
        for other_tid in unassigned_tasks:
            if tid == other_tid: continue
            o_idx = other_tid - 1
            if not (task_tw_upper[idx] < task_tw_lower[o_idx] or task_tw_lower[idx] > task_tw_upper[o_idx]):
                overlaps += 1
        
        # Spatial centrality (distance to other tasks)
        avg_dist_to_others = 0
        valid_coords = 0
        for other_tid in unassigned_tasks:
            if tid == other_tid: continue
            dist = time_matrix.get(f"{tid}_{other_tid}", 0.5) # Use 0.5h as default if not found
            avg_dist_to_others += dist
            valid_coords += 1
        avg_dist = avg_dist_to_others / max(valid_coords, 1)
        
        # Priority: Crowded time + narrow window + spatially central
        # Central tasks are better to do early to minimize future transit
        entropy_score = (overlaps * 2.0) + (1.0 / (window_width + 0.5)) + (1.0 / (avg_dist + 1.0))
        task_priorities.append((tid, entropy_score))
    
    # Sort by descending entropy (hardest/most central tasks first)
    task_priorities.sort(key=lambda x: x[1], reverse=True)
    
    # 2. Evaluate Tugboat Candidates for High-Priority Tasks
    for target_task, _ in task_priorities:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_allowed = task_max_tugs[t_idx]
        
        tug_candidates = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            fuel_used = problem_state['get_tugboat_fuel_used'](k)
            
            # Transit to task
            key_to = f"{curr_loc}_{target_task}"
            if key_to not in time_matrix: continue
            t_transit = time_matrix[key_to]
            
            arrival = curr_time + t_transit
            start_time = max(arrival, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            # Return to depot (safety check)
            key_home = f"{target_task}_{num_tasks + 1}"
            t_home = time_matrix.get(key_home, 0.0)
            
            # Feasibility
            if start_time > task_tw_upper[t_idx] or (end_time + t_home) > planning_horizon:
                continue
            
            # Fuel check (Transit + Service + Return)
            f_transit = t_transit * tug_beta[k] * tug_hp[k]
            f_service = task_service_time[t_idx] * tug_alpha[k] * tug_hp[k]
            f_home = t_home * tug_beta[k] * tug_hp[k]
            
            if (fuel_used + f_transit + f_service + f_home) > tug_fuel_cap[k]:
                continue
            
            # Merit: Fuel efficiency + ready time + "flexibility" (remaining fuel)
            fuel_efficiency = f_service / (f_transit + f_service + 0.1)
            remaining_fuel_ratio = (tug_fuel_cap[k] - (fuel_used + f_transit + f_service)) / tug_fuel_cap[k]
            
            merit_score = (fuel_efficiency * 10.0) - (start_time * 2.0) + (remaining_fuel_ratio * 5.0)
            
            tug_candidates.append({
                'id': k,
                'merit': merit_score,
                'ready': start_time,
                'hp': tug_hp[k]
            })
            
        if not tug_candidates:
            continue
            
        # 3. Regret-Based Tugboat Selection
        # Attempt to form the best group
        tug_candidates.sort(key=lambda x: x['merit'], reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        
        # Greedy selection from candidates to satisfy HP
        for cand in tug_candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            if current_hp >= req_hp:
                break
        
        # Validate group
        if current_hp >= req_hp and len(selected_tugs) <= max_allowed:
            final_start = max(t['ready'] for t in selected_tugs)
            if final_start <= task_tw_upper[t_idx]:
                ids = [t['id'] for t in selected_tugs]
                
                # Check if we should use Append or Insert (standardizing on Append for end-of-route)
                # But since we use get_tugboat_state which looks at the end of the route, Append is logically correct
                return AppendTaskOperator(
                    tugboat_ids=ids if len(ids) > 1 else ids[0],
                    task_id=target_task,
                    start_time=final_start
                ), algorithm_data

    # Fallback: If no high-entropy task is feasible, return None to let other heuristics try
    return None, algorithm_data