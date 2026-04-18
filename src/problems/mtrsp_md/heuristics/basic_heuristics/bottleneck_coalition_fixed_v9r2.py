from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def bottleneck_coalition_fixed_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Criteria Bottleneck-Aware Heuristic (MCBA) - Fixed for Feasibility.
    
    Fixes:
    1. Accurate cumulative fuel tracking for entire routes.
    2. Strict validation of return-to-base constraints (time and fuel).
    3. Correct base capacity counting for already dispatched tugboats.
    4. Synchronized start time validation across collaborative tugboats.
    """
    
    # 1. Extract Data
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

    # 3. Calculate Accurate Tugboat States
    tug_states = []
    base_usage = {} # Tracks how many tugboats from each base are used
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_id)
        
        # Reconstruct current route stats to ensure fuel/time feasibility
        if routes[k]:
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_time = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_time * tug_betas[k] * tug_hp[k]
                
                # Service task
                s_time = task_start_times[tid]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = s_time + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            base_usage[b_idx] = base_usage.get(b_idx, 0) + 1
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'cap': tug_fuel_cap[k],
            'is_active': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    scored_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        hp_needed = task_hp_req[t_idx]
        
        feasible_tugs_for_task = []
        for tug in tug_states:
            # Constraint: Base Departure Capacity
            if not tug['is_active']:
                if base_usage.get(tug['b_idx'], 0) >= base_caps[tug['b_idx']]:
                    continue
            
            # Constraint: Reachability
            tk_key = f"{tug['node']}_{tid}"
            if tk_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            
            # Constraint: Time Window (Latest start)
            if early_start > task_tw_upper[t_idx]: continue
            
            # Constraint: Return Path (Must be able to return to home base)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            # Calculate Fuel and Time for this task + Return
            fuel_to_task = time_matrix[tk_key] * tug_betas[tug['id']] * tug['hp']
            fuel_service = task_durations[t_idx] * tug_alphas[tug['id']] * tug['hp']
            fuel_return = time_matrix[ret_key] * tug_betas[tug['id']] * tug['hp']
            
            total_fuel_after = tug['fuel'] + fuel_to_task + fuel_service + fuel_return
            total_time_after = early_start + task_durations[t_idx] + time_matrix[ret_key]
            
            if total_fuel_after <= tug['cap'] and total_time_after <= horizon:
                feasible_tugs_for_task.append({
                    'id': tug['id'], 'arrival': arr_time, 'early_start': early_start, 
                    'fuel_incr': fuel_to_task + fuel_service, 'hp': tug['hp'], 
                    'b_idx': tug['b_idx'], 'is_new': not tug['is_active']
                })
        
        if not feasible_tugs_for_task: continue
        
        # Sort to prioritize tugs that arrive early
        feasible_tugs_for_task.sort(key=lambda x: x['early_start'])
        
        # Coalition Search
        best_coalition = None
        min_hp_waste = float('inf')
        search_pool = feasible_tugs_for_task[:6] # Keep small for efficiency
        
        for r in range(1, min(len(search_pool), task_max_vessels[t_idx]) + 1):
            for combo in combinations(search_pool, r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_needed: continue
                
                # All tugs must start at the same time (the latest of their arrivals)
                sync_start = max(max(c['early_start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Re-verify fuel/time for ALL members with the sync_start
                feasible_combo = True
                total_combo_cost = 0
                for c in combo:
                    dest_node = num_tasks + abs(tug_bases[c['id']])
                    ret_time = time_matrix[f"{tid}_{dest_node}"]
                    if sync_start + task_durations[t_idx] + ret_time > horizon:
                        feasible_combo = False; break
                    total_combo_cost += c['fuel_incr']
                
                if not feasible_combo: continue
                
                hp_waste = total_hp - hp_needed
                if hp_waste < min_hp_waste:
                    min_hp_waste = hp_waste
                    best_coalition = {
                        'tugs': [c['id'] for c in combo],
                        'start': sync_start,
                        'cost': total_combo_cost,
                        'new_dispatches': [c['b_idx'] for c in combo if c['is_new']]
                    }
        
        if best_coalition:
            # Scoring Logic
            window_width = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 1.0
            tightness = 1.0 / window_width
            intensity = hp_needed / (sum(tug_hp)/num_tugboats)
            
            # Penalty for using bases already near capacity
            base_penalty = 0.0
            for b_idx in best_coalition['new_dispatches']:
                base_penalty += (base_usage.get(b_idx, 0) / base_caps[b_idx])
            
            score = (10.0 * tightness) + (5.0 * intensity) - (best_coalition['cost'] / 5000.0) - (2.0 * base_penalty)
            
            scored_candidates.append({
                'op': AppendTaskOperator(best_coalition['tugs'], tid, best_coalition['start']),
                'score': score
            })

    if not scored_candidates:
        return None, {}

    # Return best feasible candidate
    scored_candidates.sort(key=lambda x: x['score'], reverse=True)
    return scored_candidates[0]['op'], {}