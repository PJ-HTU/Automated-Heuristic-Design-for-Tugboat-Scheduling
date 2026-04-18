from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_morb_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Objective Regret-Informed Bottleneck (MORB) Heuristic - Fixed for Feasibility.
    
    Fixes include:
    - Precise base capacity tracking (delta_b).
    - Cumulative fuel consumption validation including return-to-base.
    - Strict planning horizon and time window synchronization for coalitions.
    - Sparse matrix key validation.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Tugboat and Base States
    tug_states = []
    # Base IDs are -1, -2, ... -p. Mapping to index 0, 1, ... p-1
    base_dispatch_count = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_dispatch_count[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k])
                # Service fuel
                c_fuel += (task_durations[t_idx] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev = str(tid)
            c_node = prev
        
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 
            'hp': tug_hp[k], 'base': b_id, 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Tasks
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        hp_needed = task_hp_req[t_idx]
        
        feasible_tugs_for_task = []
        for tug in tug_states:
            k = tug['id']
            
            # Constraint (C7/C8): Base Capacity
            # If tug is not in use, it will increase dispatch count. Check if base is full.
            if not tug['in_use']:
                if base_dispatch_count[tug['base']] >= base_caps[abs(tug['base'])-1]:
                    continue
            
            # Constraint (C12/C13): Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Constraint (C4/C9): Return-to-base (must be home base)
            ret_node = num_tasks + abs(tug['base'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            ret_time_val = time_matrix[ret_key]
            
            # Fuel and Horizon Checks (C11/C14)
            # Trip = travel to task + service + travel to base
            added_fuel = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                         (ret_time_val * tug_betas[k] * tug['hp'])
            
            # Logic: Current fuel + added fuel (transit + service + return) <= capacity
            # Note: We assume the tug returns to base after THIS task for feasibility check
            if (tug['fuel'] + added_fuel <= tug_fuel_cap[k]):
                start_poss = max(arr_time, task_tw_lower[t_idx])
                if start_poss + task_durations[t_idx] + ret_time_val <= horizon:
                    feasible_tugs_for_task.append({
                        'id': k, 'arr': arr_time, 'hp': tug['hp'], 
                        'fuel_inc': added_fuel, 'ret_time': ret_time_val
                    })
        
        if not feasible_tugs_for_task:
            continue

        # Build potential coalitions
        coalition_options = []
        # Sort by arrival time to minimize waiting
        feasible_tugs_for_task.sort(key=lambda x: x['arr'])
        search_tugs = feasible_tugs_for_task[:min(len(feasible_tugs_for_task), 8)]
        
        max_v = min(len(search_tugs), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            for combo in combinations(search_tugs, r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_needed: continue
                
                # Synchronization: Task starts when the last tug arrives
                start_t = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if start_t > task_tw_upper[t_idx]: continue
                
                # Final check: can all tugs in combo return to base after finishing?
                possible = True
                for c in combo:
                    if start_t + task_durations[t_idx] + c['ret_time'] > horizon:
                        possible = False
                        break
                if not possible: continue
                
                # Scoring: Combination of fuel efficiency and time slack
                total_fuel_inc = sum(c['fuel_inc'] for c in combo)
                time_waste = sum(start_t - c['arr'] for c in combo)
                score = (total_fuel_inc * 0.01) + (time_waste * 2.0) + (total_hp * 0.05)
                
                coalition_options.append({'tugs': [c['id'] for c in combo], 'start': start_t, 'score': score})
        
        if not coalition_options:
            continue
            
        coalition_options.sort(key=lambda x: x['score'])
        
        # Regret Calculation
        regret = 1000.0 if len(coalition_options) == 1 else coalition_options[1]['score'] - coalition_options[0]['score']
        urgency = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) # Smaller window = higher priority
        
        # Priority: High regret, tight window, low cost
        priority = (regret * 0.8) - (urgency * 0.5) - (coalition_options[0]['score'] * 0.1)
        
        task_candidates.append({
            'op': AppendTaskOperator(coalition_options[0]['tugs'], tid, coalition_options[0]['start']),
            'priority': priority
        })

    # 5. Execute Best Candidate
    if not task_candidates:
        return None, {}
    
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    return task_candidates[0]['op'], {}