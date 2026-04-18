from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def morb_lookahead_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Objective Regret-Informed Bottleneck (MORB) Heuristic.
    
    This heuristic focuses on 'Regret' (opportunity cost) and 'Resource Scarcity'.
    It prioritizes tasks that have limited windows or limited tugboat availability,
    while protecting high-horsepower tugboats for demanding tasks.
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
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    # Global stats for normalization
    avg_tug_hp = sum(tug_hp) / num_tugboats if num_tugboats > 0 else 1.0
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 
            'hp': tug_hp[k], 'base': b_id, 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Tasks using Regret and Bottleneck logic
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        hp_needed = task_hp_req[t_idx]
        
        # Find feasible tugs for this task
        feasible_tugs_for_task = []
        for tug in tug_states:
            k = tug['id']
            # Base Capacity
            if not tug['in_use'] and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Return-to-base
            ret_node = num_tasks + abs(tug['base'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            ret_time = time_matrix[ret_key]
            
            # Fuel and Horizon
            fuel_trip = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                        (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                        (ret_time * tug_betas[k] * tug['hp'])
            
            if (tug['fuel'] + fuel_trip <= tug_fuel_cap[k]) and (max(arr_time, task_tw_lower[t_idx]) + task_durations[t_idx] + ret_time <= horizon):
                # Calculate Scarcity Penalty: Using a high-HP tug for a low-HP task
                hp_waste_potential = max(0, tug['hp'] - hp_needed) if hp_needed > 0 else tug['hp']
                
                feasible_tugs_for_task.append({
                    'id': k, 'arr': arr_time, 'hp': tug['hp'], 
                    'fuel': fuel_trip, 'hp_waste': hp_waste_potential
                })
        
        if not feasible_tugs_for_task:
            continue

        # Build potential coalitions and find top 2 (for regret)
        coalition_options = []
        feasible_tugs_for_task.sort(key=lambda x: x['arr'])
        
        # Limit search space for combinations
        search_tugs = feasible_tugs_for_task[:min(len(feasible_tugs_for_task), 10)]
        max_v = min(len(search_tugs), task_max_vessels[t_idx])
        
        for r in range(1, max_v + 1):
            for combo in combinations(search_tugs, r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_needed: continue
                
                start_t = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if start_t > task_tw_upper[t_idx]: continue
                
                # Efficiency Score: Fuel + HP Waste + Time Waste
                total_fuel = sum(c['fuel'] for c in combo)
                total_hp_waste = sum(c['hp_waste'] for c in combo)
                time_sync_waste = sum(start_t - c['arr'] for c in combo)
                
                # Normalize and weight
                score = (total_fuel * 0.02) + (total_hp_waste * 0.5) + (time_sync_waste * 5.0)
                coalition_options.append({'tugs': [c['id'] for c in combo], 'start': start_t, 'score': score})
        
        if not coalition_options:
            continue
            
        coalition_options.sort(key=lambda x: x['score'])
        
        # Regret is the difference between best and second best option
        # High regret means this task MUST be done with these specific tugs now
        regret = 0.0
        if len(coalition_options) > 1:
            regret = coalition_options[1]['score'] - coalition_options[0]['score']
        else:
            regret = 500.0 # Very high regret if only one option exists
            
        # Task Urgency
        urgency = (horizon - task_tw_upper[t_idx]) / (horizon + 1)
        
        # Final priority score
        final_priority = (regret * 0.7) + (urgency * 100.0) - (coalition_options[0]['score'] * 0.1)
        
        task_candidates.append({
            'op': AppendTaskOperator(coalition_options[0]['tugs'], tid, coalition_options[0]['start']),
            'priority': final_priority
        })

    # 5. Execute Best Candidate
    if not task_candidates:
        return None, {}
    
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    return task_candidates[0]['op'], {}