from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatiotemporal_regret_v2_f8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatiotemporal Regret-Based Coalition Heuristic (SRCH) - Fixed for Feasibility.
    
    Ensures feasibility by:
    1. Correctly calculating total mission fuel (Origin -> Tasks -> Destination).
    2. Strict Base Capacity tracking.
    3. Precise Time Window and Planning Horizon validation.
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

    # 3. Assess Current Tugboat States and Base Loads
    tug_states = []
    # Calculate current base load based on tugboats that have at least one task
    base_indices = {b_id: i for i, b_id in enumerate(sorted(list(set(tug_bases))))}
    base_current_usage = [0] * len(base_caps)
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_time = 0.0
        c_node = str(b_id)
        
        if routes[k]:
            base_current_usage[b_idx] += 1
            for tid in routes[k]:
                c_time = task_start_times[tid] + task_durations[tid-1]
                c_node = str(tid)
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'is_new': (len(routes[k]) == 0)
        })

    # 4. Evaluate Tasks
    task_candidates = []
    # Limit search to most urgent tasks to keep performance high
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    search_scope = uncompleted[:20] 

    for tid in search_scope:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            # C7/C8: Base Capacity check
            if tug['is_new'] and base_current_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # C12/C13: Reachability and Timing
            edge_to_task = f"{tug['node']}_{tid}"
            if edge_to_task not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[edge_to_task]
            # C10: Time Window
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # C11: Planning Horizon & C4: Return to Home Base
            dest_node = num_tasks + abs(tug['b_id'])
            edge_to_base = f"{tid}_{dest_node}"
            if edge_to_base not in time_matrix: continue
            
            finish_time = start_time + task_durations[t_idx]
            return_time = finish_time + time_matrix[edge_to_base]
            if return_time > horizon + 1e-6: continue
            
            # C14: Fuel Capacity (Must calculate total route fuel)
            # 1. Fuel from existing route
            current_fuel = 0.0
            prev = str(tug['b_id'])
            for r_tid in routes[tug['id']]:
                current_fuel += time_matrix[f"{prev}_{r_tid}"] * tug_betas[tug['id']] * tug_hp[tug['id']]
                current_fuel += task_durations[r_tid-1] * tug_alphas[tug['id']] * tug_hp[tug['id']]
                prev = str(r_tid)
            
            # 2. Fuel for the new task and the return trip
            new_leg_fuel = time_matrix[edge_to_task] * tug_betas[tug['id']] * tug_hp[tug['id']]
            service_fuel = task_durations[t_idx] * tug_alphas[tug['id']] * tug_hp[tug['id']]
            return_leg_fuel = time_matrix[edge_to_base] * tug_betas[tug['id']] * tug_hp[tug['id']]
            
            if current_fuel + new_leg_fuel + service_fuel + return_leg_fuel > tug_fuel_cap[tug['id']] + 1e-6:
                continue
            
            feasible_tugs.append({
                'id': tug['id'], 'hp': tug['hp'], 'arr': arr_time, 
                'marginal_cost': new_leg_fuel + service_fuel
            })

        if not feasible_tugs: continue

        # Coalition logic
        coalitions = []
        feasible_tugs.sort(key=lambda x: x['marginal_cost'] / x['hp'])
        
        max_v = min(len(feasible_tugs), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            # Check best combinations of size r
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 6)], r):
                if sum(c['hp'] for c in combo) >= task_hp_req[t_idx] - 1e-6:
                    s_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                    total_c = sum(c['marginal_cost'] for c in combo)
                    coalitions.append({'tugs': [c['id'] for c in combo], 'start': s_start, 'cost': total_c})
        
        if not coalitions: continue
        coalitions.sort(key=lambda x: x['cost'])
        
        # Regret: Cost difference between best and second best coalition
        regret = (coalitions[1]['cost'] - coalitions[0]['cost']) if len(coalitions) > 1 else 500.0
        
        task_candidates.append({
            'tid': tid, 
            'best_coalition': coalitions[0], 
            'regret': regret,
            'urgency': (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 1.0)
        })

    if not task_candidates:
        return None, {}

    # 5. Selection with Score
    # Prioritize high regret (tasks that will become very expensive if not picked) 
    # and low urgency (tight time windows)
    best_cand = max(task_candidates, key=lambda x: (x['regret'] / (x['urgency'] + 0.1)))
    
    return AppendTaskOperator(
        tugboat_ids=best_cand['best_coalition']['tugs'],
        task_id=best_cand['tid'],
        start_time=best_cand['best_coalition']['start']
    ), {}