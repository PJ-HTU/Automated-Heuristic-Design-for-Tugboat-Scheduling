from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_regret_h2n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-Based Assignment (STRA).
    
    This heuristic focuses on minimizing 'opportunity cost' by identifying tasks 
    with high regret (limited feasible options) and high spatial synergy.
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

    # 3. Pre-calculate Tugboat Status
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'cap': tug_fuel_cap[k]
        })

    # 4. Calculate Task Feasibility and Potential Scores
    task_evals = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            # Base capacity check for first departure
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
                
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            f_needed = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_needed <= tug['cap']:
                feasible_tugs.append({
                    'id': k, 'start': start_time, 'cost': f_needed, 'hp': tug['hp']
                })
        
        if not feasible_tugs: continue
        
        # Determine best coalition for this task
        feasible_tugs.sort(key=lambda x: (x['start'], x['cost']))
        best_coalition = None
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:6], r): # Greedy subset
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                sync_start = max(max(c['arr'] for c in combo if 'arr' in c) if any('arr' in c for c in combo) else 0, 
                                 max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Verify return horizon
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_bases[c['id']])}"] > horizon for c in combo):
                    continue
                
                total_c = sum(c['cost'] for c in combo)
                if best_coalition is None or total_c < best_coalition['cost']:
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start, 'cost': total_c}
        
        if best_coalition:
            task_evals.append({'tid': tid, 'coalition': best_coalition, 'num_feasible': len(feasible_tugs)})

    if not task_evals:
        return None, {}

    # 5. Regret-Based Selection
    # Regret here is simplified: tasks with fewer feasible tugs get higher priority
    # Combined with spatial synergy (low cost) and urgency.
    best_op = None
    max_score = -float('inf')
    
    for eval_item in task_evals:
        tid = eval_item['tid']
        t_idx = tid - 1
        coalition = eval_item['coalition']
        
        # Component 1: Regret (Inverse of feasibility pool)
        regret_factor = 1.0 / (eval_item['num_feasible'] + 0.1)
        
        # Component 2: Temporal Urgency
        urgency = (horizon - task_tw_upper[t_idx]) / horizon
        
        # Component 3: Spatial Synergy (Fuel efficiency)
        # We look at cost relative to the horsepower provided
        efficiency = sum(tug_hp[k] for k in coalition['tugs']) / (coalition['cost'] + 1.0)
        
        # Component 4: Base Balancing
        balance_penalty = 0.0
        for k in coalition['tugs']:
            if not routes[k]:
                b_idx = abs(tug_bases[k]) - 1
                balance_penalty += (base_usage[b_idx] / base_caps[b_idx])

        # Final score synthesis
        score = (12.0 * regret_factor) + (7.0 * urgency) + (1.5 * efficiency) - (2.0 * balance_penalty)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=coalition['tugs'],
                task_id=tid,
                start_time=coalition['start']
            )

    return best_op, {}