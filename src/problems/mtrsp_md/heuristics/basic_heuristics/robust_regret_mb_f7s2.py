from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_regret_mb_f7s2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatial-Temporal Regret Heuristic (R-STRH).
    Fixes feasibility issues regarding fuel capacity, base limits, and collaborative timing.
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

    # 3. Precise Tugboat State Tracking
    tug_states = []
    base_usage = {} # Tracks how many tugboats have departed from each base
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        base_usage[b_idx] = base_usage.get(b_idx, 0)
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(b_id)
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel to task
                move_key = f"{prev}_{tid}"
                c_fuel += time_matrix.get(move_key, 0.0) * tug_betas[k] * tug_hp[k]
                # Serve task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 
            'alpha': tug_alphas[k], 'beta': tug_betas[k], 'active': len(routes[k]) > 0
        })

    # 4. Evaluate Tasks
    task_proposals = []
    # Limit search breadth for efficiency
    search_targets = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])[:15]

    for tid in search_targets:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base departure capacity check
            if not tug['active'] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Reachability Check
            move_to_task = f"{tug['node']}_{tid}"
            if move_to_task not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[move_to_task]
            # C10: Time Window Check
            if arr_time > task_tw_upper[t_idx]: continue
            
            # C4 & C9: Return path to home base
            dest_node = num_tasks + abs(tug['b_id'])
            return_home = f"{tid}_{dest_node}"
            if return_home not in time_matrix: continue
            
            # C11: Planning Horizon Check (Start + Duration + Return)
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            if earliest_start + task_durations[t_idx] + time_matrix[return_home] > horizon:
                continue
            
            # C14: Precise Fuel Check
            f_in = time_matrix[move_to_task] * tug['beta'] * tug['hp']
            f_srv = task_durations[t_idx] * tug['alpha'] * tug['hp']
            f_out = time_matrix[return_home] * tug['beta'] * tug['hp']
            # We must be able to complete current path + new task + return trip
            if tug['fuel'] + f_in + f_srv + f_out > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_in + f_srv, 'return_f': f_out
            })

        if not feasible_tugs: continue

        # 5. Coalition Formation (C1 & C2)
        feasible_tugs.sort(key=lambda x: x['cost'])
        coalitions = []
        
        # Check combinations to satisfy horsepower
        max_v = min(len(feasible_tugs), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            # Focus on cheapest tugs for the specific task to calculate regret accurately
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 6)], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                # Global start time for all tugs in coalition
                s_time = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if s_time > task_tw_upper[t_idx]: continue
                
                # Check if all can still return home given the synchronized start time
                valid_coalition = True
                total_cost = 0
                for c in combo:
                    dest_node = num_tasks + abs(tug_bases[c['id']])
                    if s_time + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon:
                        valid_coalition = False
                        break
                    total_cost += c['cost']
                
                if valid_coalition:
                    coalitions.append({'tugs': [c['id'] for c in combo], 'start': s_time, 'cost': total_cost})
        
        if coalitions:
            coalitions.sort(key=lambda x: x['cost'])
            best_c = coalitions[0]
            # Regret: Cost difference to the next best coalition
            regret = (coalitions[1]['cost'] - best_c['cost']) if len(coalitions) > 1 else (best_c['cost'] * 0.2)
            
            # Urgency and proximity logic
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            score = (regret * 1.5) + (urgency * 20.0) - (best_c['cost'] * 0.0005)
            task_proposals.append((score, best_c, tid))

    if not task_proposals:
        return None, {}

    # Pick the best task based on regret and urgency
    task_proposals.sort(key=lambda x: x[0], reverse=True)
    _, best_coalition, best_tid = task_proposals[0]

    return AppendTaskOperator(
        tugboat_ids=best_coalition['tugs'],
        task_id=best_tid,
        start_time=best_coalition['start']
    ), {}