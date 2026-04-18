from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_regret_h3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-Aware Heuristic (STRAH).
    
    This heuristic focuses on 'Resource Regret' and 'Opportunity Cost'. 
    It identifies tasks that have limited efficient tugboat options and 
    prioritizes them before their windows of opportunity close.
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

    # 3. Pre-calculate Tugboat States and Base Usage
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
            'b_id': home_base, 'hp': tug_hp[k], 'beta': tug_betas[k], 'alpha': tug_alphas[k]
        })

    # 4. Task Opportunity Analysis
    # Find how many tugboats can potentially reach each task
    task_feasibility_count = {}
    for tid in uncompleted:
        count = 0
        t_idx = tid - 1
        for tug in tug_states:
            travel_key = f"{tug['node']}_{tid}"
            if travel_key in time_matrix:
                arr = tug['time'] + time_matrix[travel_key]
                if arr <= task_tw_upper[t_idx]:
                    count += 1
        task_feasibility_count[tid] = count

    # 5. Evaluate Candidates with Regret Logic
    best_op = None
    max_score = -float('inf')
    
    # Focus on tasks with fewer options or approaching deadlines
    candidates = sorted(uncompleted, key=lambda x: (task_feasibility_count[x], task_tw_upper[x-1]))
    search_limit = min(len(candidates), 15)
    
    for tid in candidates[:search_limit]:
        t_idx = tid - 1
        possible_coalitions = []
        
        # Find all feasible tugboats for this specific task
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arr_time = tug['time'] + travel_time
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_req = (travel_time * tug['beta'] * tug['hp']) + \
                    (task_durations[t_idx] * tug['alpha'] * tug['hp']) + \
                    (ret_time * tug['beta'] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Metric: efficiency + spatial alignment
            cost_metric = (travel_time * tug['beta'] * tug['hp']) / tug['hp']
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 'cost': cost_metric, 'start': start_time
            })
            
        if not feasible_tugs: continue
        
        # Build the best coalition
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        selected = []
        curr_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            if len(selected) < task_max_vessels[t_idx]:
                selected.append(ft)
                curr_hp += ft['hp']
                max_arr = max(max_arr, ft['arr'])
                if curr_hp >= task_hp_req[t_idx]: break
        
        if curr_hp < task_hp_req[t_idx]: continue
        
        # Calculate regret: if we didn't pick the best tugs, how much worse is the next best set?
        # Simplified regret: cost difference between best and next available tug for this task
        regret_val = 0.0
        if len(feasible_tugs) > len(selected):
            regret_val = feasible_tugs[len(selected)]['cost'] - selected[-1]['cost']

        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        
        # Penalty for "waiting" (asynchronicity in arrival)
        wait_penalty = sum(sync_start - t['arr'] for t in selected) / (len(selected) * horizon)
        
        # Base diversity bonus: prefer using tugs from different bases to keep options open
        unique_bases = len(set(tug_states[t['id']]['b_id'] for t in selected))
        diversity_bonus = 0.1 * unique_bases
        
        # Final Score
        # High weight on low feasibility tasks (task_feasibility_count)
        # Medium weight on regret and urgency
        score = (20.0 / (task_feasibility_count[tid] + 1)) + \
                (10.0 * regret_val) + \
                (8.0 * urgency) - \
                (5.0 * wait_penalty) + \
                diversity_bonus

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}