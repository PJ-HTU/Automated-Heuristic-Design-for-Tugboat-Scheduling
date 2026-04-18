from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_regret_h9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-Aware Heuristic (STRAH) - Version h9b2
    
    This heuristic focuses on 'Regret'—the cost of NOT scheduling a task now.
    It identifies tasks that have limited viable tugboat coalitions and prioritizes
    them before their windows of opportunity close.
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

    # 3. Pre-calculate Tugboat States
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += (t_travel * tug_betas[k] * tug_hp[k])
                c_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'base': home_base, 'hp': tug_hp[k], 'is_at_base': not routes[k]
        })

    # 4. Evaluate Candidates using Regret-like Logic
    task_proposals = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        possible_coalitions = []
        
        # Find all feasible tugs for this specific task
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            if tug['is_at_base'] and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr = tug['time'] + time_matrix[tk]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            ret_node = num_tasks + abs(tug['base'])
            rk = f"{tid}_{ret_node}"
            if rk not in time_matrix: continue
            
            ret_time = time_matrix[rk]
            if start + task_durations[t_idx] + ret_time > horizon: continue
            
            leg_fuel = (time_matrix[tk] * tug_betas[k] * tug_hp[k]) + (task_durations[t_idx] * tug_alphas[k] * tug_hp[k])
            total_fuel = tug['fuel'] + leg_fuel + (ret_time * tug_betas[k] * tug_hp[k])
            
            if total_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr, 'cost': leg_fuel, 'idle': start - arr
            })

        if not feasible_tugs: continue
        
        # Build potential coalitions (Greedy subsets)
        # We sort by arrival time and cost to find a few "good" options
        feasible_tugs.sort(key=lambda x: (x['arr'], x['cost']))
        
        # Strategy: Try different starting tugs to generate multiple coalition options for regret calculation
        for start_idx in range(min(3, len(feasible_tugs))):
            current_coalition = []
            curr_hp = 0.0
            max_arr = 0.0
            total_cost = 0.0
            
            # Pick tugs starting from start_idx
            for i in range(start_idx, len(feasible_tugs)):
                ft = feasible_tugs[i]
                if len(current_coalition) >= task_max_vessels[t_idx]: break
                current_coalition.append(ft['id'])
                curr_hp += ft['hp']
                max_arr = max(max_arr, ft['arr'])
                total_cost += ft['cost']
                if curr_hp >= task_hp_req[t_idx]: break
            
            if curr_hp >= task_hp_req[t_idx]:
                start_t = max(max_arr, task_tw_lower[t_idx])
                possible_coalitions.append({'tugs': current_coalition, 'start': start_t, 'cost': total_cost})
        
        if possible_coalitions:
            # Sort coalitions by cost
            possible_coalitions.sort(key=lambda x: x['cost'])
            best_c = possible_coalitions[0]
            
            # Regret = Second Best Cost - Best Cost (if no second best, use a fixed penalty)
            regret = (possible_coalitions[1]['cost'] - best_c['cost']) if len(possible_coalitions) > 1 else 500.0
            
            # Urgency factor: How much of the window is left
            window_tightness = 1.0 - (task_tw_upper[t_idx] - best_c['start']) / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
            
            # Final Score: High regret and high urgency are prioritized
            score = regret * 0.4 + window_tightness * 1000.0 - (best_c['cost'] * 0.1)
            
            task_proposals.append({
                'task_id': tid,
                'op': AppendTaskOperator(tugboat_ids=best_c['tugs'], task_id=tid, start_time=best_c['start']),
                'score': score
            })

    if not task_proposals:
        return None, {}

    # 5. Select the best proposal based on our composite score
    task_proposals.sort(key=lambda x: x['score'], reverse=True)
    return task_proposals[0]['op'], {}