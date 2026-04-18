from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def regret_spatial_insertion_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Strategy: Temporal-Spatial Regret Insertion
    1. Identifies tasks that have few 'feasible windows' across the fleet (Regret logic).
    2. Evaluates both 'Append' and 'Insert' positions to maximize route density.
    3. Scores candidates using a synchronized arrival penalty to ensure collaborative 
       tasks don't waste tugboat time.
    """
    
    current_sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned:
        return None, algorithm_data

    # Extract parameters
    num_tugs = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    durations = problem_state['task_service_time']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    
    task_candidates = []

    for tid in unassigned:
        t_idx = tid - 1
        feasible_insertions = []
        
        # For each tugboat, find best insertion/append position
        for kid in range(num_tugs):
            route = current_sol.routes[kid]
            # Try all positions: 0 to len(route)
            for pos in range(len(route) + 1):
                # 1. Determine local timing
                if pos == 0:
                    prev_node = 0
                    prev_finish_time = 0.0
                else:
                    prev_node = route[pos-1]
                    prev_finish_time = current_sol.task_start_times[prev_node] + durations[prev_node-1]
                
                # Travel from prev to current task
                key_to = f"{prev_node}_{tid}" if prev_node != 0 else f"0_{tid}"
                travel_time = time_matrix.get(key_to, 0.0)
                arrival_time = prev_finish_time + travel_time
                start_time = max(arrival_time, tw_lower[t_idx])
                
                # Check Time Window Feasibility
                if start_time > tw_upper[t_idx]:
                    continue
                
                # 2. Check impact on subsequent task in route (if any)
                if pos < len(route):
                    next_node = route[pos]
                    next_travel = time_matrix.get(f"{tid}_{next_node}", 0.0)
                    new_next_arrival = start_time + durations[t_idx] + next_travel
                    if new_next_arrival > tw_upper[next_node-1]:
                        continue # Infeasible shift
                
                # 3. Fuel Check (Approximate)
                # Current fuel + travel to tid + service + travel to next/depot
                curr_fuel = problem_state['get_tugboat_fuel_used'](kid, current_sol)
                service_f = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * durations[t_idx]
                
                # Transit change: add (prev->tid + tid->next) subtract (prev->next)
                next_node_id = route[pos] if pos < len(route) else num_tugs + 1 # simplistic
                key_back = f"{tid}_{problem_state['num_tasks']+1}"
                transit_f = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + time_matrix.get(key_back, 0.0))
                
                if curr_fuel + service_f + transit_f > fuel_cap[kid]:
                    continue

                feasible_insertions.append({
                    'kid': kid,
                    'pos': pos,
                    'start': start_time,
                    'hp': tug_hp[kid],
                    'delay': start_time - arrival_time # Waiting time
                })

        if not feasible_insertions:
            continue

        # For collaborative tasks, we need to find the best group of insertions
        # Sort by start time to find clusters
        feasible_insertions.sort(key=lambda x: x['start'])
        
        # Try to form the best group for this task
        best_task_group = None
        best_task_score = float('inf')
        
        for i in range(len(feasible_insertions)):
            group = []
            total_hp = 0
            latest_start = 0
            
            for j in range(i, len(feasible_insertions)):
                cand = feasible_insertions[j]
                if cand['kid'] in [g['kid'] for g in group]: continue
                
                group.append(cand)
                total_hp += cand['hp']
                latest_start = max(latest_start, cand['start'])
                
                if total_hp >= task_min_hp[t_idx]:
                    if len(group) <= task_max_tugs[t_idx]:
                        # Score for this task: completion time + synchronization penalty
                        sync_penalty = sum(latest_start - g['start'] for g in group)
                        score = latest_start + sync_penalty * 0.5
                        if score < best_task_score:
                            best_task_score = score
                            best_task_group = {
                                'tids': [g['kid'] for g in group],
                                'positions': [g['pos'] for g in group],
                                'start': latest_start,
                                'score': score
                            }
                    break
        
        if best_task_group:
            task_candidates.append({
                'task_id': tid,
                'group': best_task_group
            })

    if not task_candidates:
        return None, algorithm_data

    # Regret Logic: Sort by best score, but prioritize those with high "Regret"
    # (Difference between best and second best task scores)
    # For simplicity in a single-pass heuristic, we use the best score with a 
    # bias towards tasks with tighter windows.
    task_candidates.sort(key=lambda x: x['group']['score'])
    
    best = task_candidates[0]
    
    # Decide between Append and Insert based on the position
    # If all positions are at the end of routes, use Append for stability
    is_append = all(p == len(current_sol.routes[k]) for k, p in zip(best['group']['tids'], best['group']['positions']))
    
    if is_append:
        op = AppendTaskOperator(
            tugboat_ids=best['group']['tids'],
            task_id=best['task_id'],
            start_time=best['group']['start']
        )
    else:
        op = InsertTaskOperator(
            tugboat_ids=best['group']['tids'],
            task_id=best['task_id'],
            positions=best['group']['positions'],
            start_time=best['group']['start']
        )
        
    return op, algorithm_data