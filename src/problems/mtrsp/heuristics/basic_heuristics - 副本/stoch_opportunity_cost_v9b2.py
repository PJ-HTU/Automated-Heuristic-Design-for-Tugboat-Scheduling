from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple, Any

def stoch_opportunity_cost_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Spatio-Temporal Opportunity Cost (STOC) Heuristic.
    Focuses on identifying 'bottleneck' tasks by calculating the opportunity cost of 
    tugboat assignments and using a spatiotemporal density metric.
    """
    
    # 1. Extract Data and Helpers
    unassigned = problem_state['get_unassigned_tasks']()
    if not unassigned:
        return None, algorithm_data

    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    get_tugboat_state = problem_state['get_tugboat_state']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']

    # 2. Evaluate Feasibility and Local Costs for all Unassigned Tasks
    task_evals = {}
    for t_id in unassigned:
        t_idx = t_id - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            state = get_tugboat_state(k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            fuel_used = get_tugboat_fuel_used(k)
            
            # Distance and Timing
            move_key = f"{curr_loc}_{t_id}"
            t_travel = time_matrix.get(move_key, 1e6)
            arrival = curr_time + t_travel
            start_time = max(arrival, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]:
                continue
                
            # Completion and Return
            duration = task_service_time[t_idx]
            return_key = f"{t_id}_{num_tasks + 1}"
            t_return = time_matrix.get(return_key, 0)
            if (start_time + duration + t_return) > planning_horizon:
                continue
                
            # Fuel check
            f_travel = t_travel * tug_beta[k] * tugboat_hp[k]
            f_service = duration * tug_alpha[k] * tugboat_hp[k]
            f_return = t_return * tug_beta[k] * tugboat_hp[k]
            if (fuel_used + f_travel + f_service + f_return) > tug_fuel_cap[k]:
                continue
                
            feasible_tugs.append({
                'id': k,
                'hp': tugboat_hp[k],
                'start': start_time,
                'cost': f_travel + f_service
            })
            
        if feasible_tugs:
            task_evals[t_id] = feasible_tugs

    if not task_evals:
        return None, algorithm_data

    # 3. Task Prioritization (Opportunity Cost + Spatiotemporal Urgency)
    prioritized_tasks = []
    for t_id, tugs in task_evals.items():
        t_idx = t_id - 1
        # Opportunity Cost: How many tugboats can actually cover this task?
        # Fewer tugboats = higher priority
        coverage_score = len(tugs) / num_tugboats
        
        # Spatiotemporal Urgency: Slack + Distance to other tasks
        slack = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        
        # Spatiotemporal Density: How many other unassigned tasks are "near" in time and space
        density = 0
        for other_id in unassigned:
            if t_id == other_id: continue
            dist = time_matrix.get(f"{t_id}_{other_id}", planning_horizon)
            time_gap = abs(task_tw_lower[other_id-1] - (task_tw_lower[t_idx] + task_service_time[t_idx]))
            if dist + time_gap < 5.0: # Local cluster radius
                density += 1
        
        # Score: Lower is more urgent/critical
        # Weighted by Coverage (40%), Slack (40%), and Density (20%)
        score = (coverage_score * 5.0) + (slack * 0.5) - (density * 0.2)
        prioritized_tasks.append((t_id, score))

    prioritized_tasks.sort(key=lambda x: x[1])

    # 4. Assignment Selection (Synergistic Best-Fit)
    for t_id, _ in prioritized_tasks:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        candidates = task_evals[t_id]
        
        # Sort candidates by a blend of arrival time and HP efficiency
        # We want tugboats that arrive early but don't waste massive HP
        candidates.sort(key=lambda x: (x['start'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_k:
                    # Sync start time is the latest arrival among selected
                    final_start = max(c['start'] for c in selected_tugs)
                    
                    # Refinement: If we have multiple tugs, try to swap a high-HP tug 
                    # for a smaller one if it still satisfies HP and Timing
                    if len(selected_tugs) > 1:
                        selected_tugs.sort(key=lambda x: x['hp'], reverse=True)
                        # Minimal set check
                        refined = []
                        r_hp = 0
                        for s in selected_tugs:
                            refined.append(s)
                            r_hp += s['hp']
                            if r_hp >= req_hp: break
                        selected_tugs = refined

                    final_ids = [c['id'] for c in selected_tugs]
                    return AppendTaskOperator(
                        tugboat_ids=final_ids,
                        task_id=t_id,
                        start_time=max(final_start, task_tw_lower[t_idx])
                    ), algorithm_data
                else:
                    # If too many tugs, try again with HP-heavy tugs only
                    break
        
        # Fallback: Try selecting by HP descending to minimize boat count
        candidates.sort(key=lambda x: x['hp'], reverse=True)
        fallback_tugs = []
        f_hp = 0
        for cand in candidates:
            fallback_tugs.append(cand)
            f_hp += cand['hp']
            if f_hp >= req_hp:
                if len(fallback_tugs) <= max_k:
                    f_start = max(c['start'] for c in fallback_tugs)
                    if f_start <= task_tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=[c['id'] for c in fallback_tugs],
                            task_id=t_id,
                            start_time=f_start
                        ), algorithm_data
                break

    return None, algorithm_data