from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatiotemporal_regret_i8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatiotemporal Regret-Informed Heuristic (SRIH).
    
    Focuses on identifying 'high-regret' tasks where delaying assignment 
    drastically reduces future feasibility or increases costs.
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
                c_fuel += t_travel * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'active': len(routes[k]) > 0
        })

    # 4. Regret-Based Task Evaluation
    task_candidates = []
    
    # Analyze a subset of tasks for regret calculation
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    sample_size = min(len(uncompleted), 15)
    
    for tid in uncompleted[:sample_size]:
        t_idx = tid - 1
        possible_coalitions = []
        
        # Find all feasible tugboats for this specific task
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            if not tug['active'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr = tug['time'] + time_matrix[tk]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            ret_node = num_tasks + abs(tug['b_id'])
            rk = f"{tid}_{ret_node}"
            if rk not in time_matrix: continue
            
            ret_t = time_matrix[rk]
            if start + task_durations[t_idx] + ret_t > horizon: continue
            
            f_req = (time_matrix[tk] * tug_betas[k] * tug_hp[k]) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                    (ret_t * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr, 
                'cost': f_req - (ret_t * tug_betas[k] * tug_hp[k])
            })
            
        if not feasible_tugs: continue
        
        # Build potential coalitions (Greedy by arrival then cost)
        feasible_tugs.sort(key=lambda x: (x['arr'], x['cost']))
        
        # Check multiple coalition sizes to find 'best' and 'second best'
        current_hp = 0.0
        selected = []
        for ft in feasible_tugs:
            if len(selected) < task_max_vessels[t_idx]:
                selected.append(ft)
                current_hp += ft['hp']
                if current_hp >= task_hp_req[t_idx]:
                    start_time = max(max(t['arr'] for t in selected), task_tw_lower[t_idx])
                    total_cost = sum(t['cost'] for t in selected)
                    possible_coalitions.append({'tugs': [t['id'] for t in selected], 'start': start_time, 'cost': total_cost})
                    # We only need the best few for regret
                    if len(possible_coalitions) >= 2: break
        
        if possible_coalitions:
            best = possible_coalitions[0]
            # Regret is the cost difference to the next best option (or a penalty if no other option)
            regret = (possible_coalitions[1]['cost'] - best['cost']) if len(possible_coalitions) > 1 else 500.0
            
            # Combine Regret with Urgency and Spatiotemporal factor
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            
            # Spatial factor: how many other uncompleted tasks are near this task's end?
            proximity_bonus = 0
            for other_tid in uncompleted:
                if other_tid == tid: continue
                prox_key = f"{tid}_{other_tid}"
                if time_matrix.get(prox_key, 10.0) < 1.5:
                    proximity_bonus += 1
            
            score = (regret * 0.1) + (urgency * 15.0) + (proximity_bonus * 0.5)
            
            task_candidates.append({
                'op': AppendTaskOperator(tugboat_ids=best['tugs'], task_id=tid, start_time=best['start']),
                'score': score
            })

    if not task_candidates:
        return None, {}

    # Sort candidates by the multi-factor score
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}