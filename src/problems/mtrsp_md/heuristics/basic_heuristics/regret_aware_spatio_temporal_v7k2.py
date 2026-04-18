from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def regret_aware_spatio_temporal_v7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Objective Regret-Aware Heuristic (MORAH) - Version v7k2
    
    This heuristic focuses on 'Regret' logic - identifying tasks that will become 
    significantly more expensive if not scheduled immediately, while balancing 
    spatio-temporal efficiency and base resource preservation.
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

    # 2. Filter Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Tugboat States and Base Loads
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_busy': len(routes[k]) > 0
        })

    # 4. Evaluation Loop
    task_candidates = []
    
    # We evaluate a broader set of tasks to calculate regret
    eval_limit = min(len(uncompleted), 25)
    uncompleted_sorted = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted_sorted[:eval_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity Check
            if not tug['is_busy'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability & Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return Path & Horizon
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel Constraint
            fuel_leg = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp'])
            fuel_ret = (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + fuel_leg + fuel_ret > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': fuel_leg, 'travel': time_matrix[travel_key]
            })

        if not feasible_tugs: continue

        # Sort tugs by cost-efficiency (fuel per HP)
        feasible_tugs.sort(key=lambda x: (x['cost'] / (x['hp'] + 1e-6), x['arr']))
        
        # Build the best coalition for this task
        best_coalition = []
        curr_hp = 0.0
        max_arr = 0.0
        total_fuel = 0.0
        
        for ft in feasible_tugs:
            if len(best_coalition) >= task_max_vessels[t_idx]: break
            best_coalition.append(ft)
            curr_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            total_fuel += ft['cost']
            if curr_hp >= task_hp_req[t_idx]: break
            
        if curr_hp < task_hp_req[t_idx]: continue
        
        # Calculate a pseudo-regret: difference if we didn't use the first tug in the coalition
        # or if we had to shift the whole coalition to the next best set.
        # Simplified: Use the cost of the first tug vs the cost of the first tug not in the coalition.
        regret = 0.0
        if len(feasible_tugs) > len(best_coalition):
            next_tug = feasible_tugs[len(best_coalition)]
            regret = next_tug['cost'] - best_coalition[0]['cost']

        task_candidates.append({
            'tid': tid,
            'tugs': [t['id'] for t in best_coalition],
            'start': max(max_arr, task_tw_lower[t_idx]),
            'fuel': total_fuel,
            'regret': regret,
            'urgency': 1.0 - (task_tw_upper[t_idx] - max(max_arr, task_tw_lower[t_idx])) / horizon,
            'hp_ratio': curr_hp / (task_hp_req[t_idx] + 1e-6)
        })

    if not task_candidates:
        return None, {}

    # 5. Final Scoring: Combine Regret, Urgency, and Base Preservation
    best_op = None
    best_score = -float('inf')
    
    for cand in task_candidates:
        # Regret Weight: 3.0, Urgency Weight: 5.0, Fuel Penalty: -0.001
        score = (cand['regret'] * 0.5) + (cand['urgency'] * 8.0) - (cand['fuel'] * 0.0005)
        
        # Penalty for over-committing HP to small tasks
        if cand['hp_ratio'] > 2.0:
            score -= 2.0
            
        # Base balance: Prefer tugs from bases with more remaining capacity
        for tug_id in cand['tugs']:
            b_id = tug_bases[tug_id]
            b_idx = abs(b_id) - 1
            if not tug_states[tug_id]['is_busy']:
                rem_cap_ratio = (base_caps[b_idx] - base_usage[b_id]) / base_caps[b_idx]
                score += 1.5 * rem_cap_ratio

        if score > best_score:
            best_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=cand['tugs'],
                task_id=cand['tid'],
                start_time=cand['start']
            )

    return best_op, {}