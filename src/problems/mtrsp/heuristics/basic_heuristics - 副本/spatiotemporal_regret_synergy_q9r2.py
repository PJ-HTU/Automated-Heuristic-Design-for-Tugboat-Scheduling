from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatiotemporal_regret_synergy_q9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatiotemporal Regret-Based Synergy Heuristic.
    
    Strategy:
    1. Regret Analysis: Identifies tasks with the fewest 'valid' tugboat options.
    2. Opportunity Cost: Evaluates assignments based on how many future tasks 
       a tugboat would lose the ability to serve.
    3. HP-Tightness: Prioritizes tugboat combinations that meet horsepower 
       requirements with minimal waste.
    """
    
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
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

    # 1. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 2. Feasibility Matrix & Regret Calculation
    # task_options[task_id] = list of tugboats that can feasibly reach it
    task_options = {}
    for tid in unassigned_tasks:
        t_idx = tid - 1
        feasible_tugs = []
        for ts in tug_states:
            k = ts['id']
            # Travel logic
            key = f"{ts['loc']}_{tid}"
            if key not in time_matrix: continue
            
            travel_time = time_matrix[key]
            arrival = ts['time'] + travel_time
            start_time = max(arrival, task_tw_lower[t_idx])
            
            # Basic Feasibility (Time and Fuel)
            if start_time <= task_tw_upper[t_idx]:
                # Quick fuel check (transit + service)
                fuel_req = (travel_time * tug_beta[k] * tug_hp[k]) + (task_service_time[t_idx] * tug_alpha[k] * tug_hp[k])
                if fuel_req < ts['fuel_rem'] * 0.95: # 5% safety margin
                    feasible_tugs.append((k, start_time, fuel_req))
        
        task_options[tid] = feasible_tugs

    # Calculate Regret: Tasks with fewer options or narrower windows are more urgent
    task_priority = []
    for tid in unassigned_tasks:
        num_opts = len(task_options.get(tid, []))
        if num_opts == 0: continue
        
        t_idx = tid - 1
        window_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        # Regret Score: Inverse of options and window width
        regret_score = (1.0 / (num_opts + 0.5)) * 100 + (1.0 / (window_width + 1.0)) * 50
        task_priority.append((tid, regret_score))
    
    if not task_priority:
        return None, algorithm_data
    
    # Sort by regret (highest first)
    task_priority.sort(key=lambda x: x[1], reverse=True)

    # 3. Selection with Opportunity Cost and HP Synergy
    for tid, _ in task_priority:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_allowed = task_max_tugs[t_idx]
        
        candidates = task_options[tid] # (k, start_time, fuel_req)
        # Sort candidates by a mix of early arrival and fuel efficiency
        candidates.sort(key=lambda x: (x[1], x[2]))
        
        selected_tugs = []
        current_hp = 0.0
        
        # Try to build the best synergistic group
        for k_id, k_start, k_fuel in candidates:
            selected_tugs.append({'id': k_id, 'start': k_start, 'hp': tug_hp[k_id]})
            current_hp += tug_hp[k_id]
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_allowed:
                    # Valid group found
                    final_ids = [s['id'] for s in selected_tugs]
                    final_start = max(s['start'] for s in selected_tugs)
                    
                    # Final feasibility verification
                    if final_start <= task_tw_upper[t_idx]:
                        # Check if return to depot is possible for all
                        all_can_return = True
                        for sid in final_ids:
                            ret_key = f"{tid}_{num_tasks + 1}"
                            ret_travel = time_matrix.get(ret_key, 0)
                            if (final_start + task_service_time[t_idx] + ret_travel) > planning_horizon:
                                all_can_return = False
                                break
                        
                        if all_can_return:
                            return AppendTaskOperator(
                                tugboat_ids=final_ids if len(final_ids) > 1 else final_ids[0],
                                task_id=tid,
                                start_time=final_start
                            ), algorithm_data
                else:
                    # Heuristic group refinement: if we exceeded max_tugs, 
                    # keep the highest HP tugboats to satisfy requirement with fewer vessels
                    selected_tugs.sort(key=lambda x: x['hp'], reverse=True)
                    refined_group = []
                    refined_hp = 0
                    for s in selected_tugs:
                        refined_group.append(s)
                        refined_hp += s['hp']
                        if refined_hp >= req_hp:
                            break
                    
                    if len(refined_group) <= max_allowed:
                        final_ids = [s['id'] for s in refined_group]
                        final_start = max(s['start'] for s in refined_group)
                        if final_start <= task_tw_upper[t_idx]:
                            return AppendTaskOperator(final_ids, tid, final_start), algorithm_data
                    break

    return None, algorithm_data