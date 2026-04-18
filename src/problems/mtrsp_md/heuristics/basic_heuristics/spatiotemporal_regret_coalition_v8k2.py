from src.problems.mtrsp_md.components import *
import math

def spatiotemporal_regret_coalition_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret Coalition Heuristic.
    
    This heuristic selects tasks based on a regret-like logic: tasks that have few 
    feasible tugboat coalitions or whose best coalition is significantly better 
    than the second-best are prioritized. It also optimizes coalition building 
    by minimizing HP wastage and synchronization delays.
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

    # 3. Assess Tugboat and Base States
    tug_states = []
    base_load = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        curr_f, curr_t, curr_n = 0.0, 0.0, str(home_base)
        if routes[k]:
            base_load[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                curr_f += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                curr_t = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_n = prev
        tug_states.append({'id': k, 'node': curr_n, 'time': curr_t, 'fuel': curr_f, 'base': home_base, 'hp': tug_hp[k]})

    # 4. Evaluate Tasks and Build Coalitions
    task_candidates = []
    
    # Heuristic pruning: only look at the most urgent tasks to keep regret calculation efficient
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    eval_limit = min(len(uncompleted), 15)
    
    for tid in uncompleted[:eval_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity check
            if not routes[k] and base_load[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Spatio-temporal reachability
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr_t = tug['time'] + time_matrix[tk]
            start_t = max(arr_t, task_tw_lower[t_idx])
            if start_t > task_tw_upper[t_idx]: continue
            
            # Return path and fuel
            dest_n = num_tasks + abs(tug['base'])
            rk = f"{tid}_{dest_n}"
            if rk not in time_matrix: continue
            
            fuel_needed = (time_matrix[tk] * tug_betas[k] * tug['hp']) + \
                          (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                          (time_matrix[rk] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + fuel_needed > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_t, 
                'travel': time_matrix[tk], 'fuel_cost': fuel_needed
            })
            
        if not feasible_tugs: continue
        
        # Build potential coalitions (Greedy approaches for the 'best' and 'second best')
        # Sort by efficiency: travel time + HP suitability
        feasible_tugs.sort(key=lambda x: (x['arr'], x['travel']))
        
        coalitions = []
        # Try a few different starting tugboats to find different coalition options
        for start_idx in range(min(len(feasible_tugs), 3)):
            current_coalition = []
            current_hp = 0.0
            max_arr = 0.0
            
            for i in range(start_idx, len(feasible_tugs)):
                ft = feasible_tugs[i]
                if len(current_coalition) >= task_max_vessels[t_idx]: break
                current_coalition.append(ft)
                current_hp += ft['hp']
                max_arr = max(max_arr, ft['arr'])
                if current_hp >= task_hp_req[t_idx]: break
            
            if current_hp >= task_hp_req[t_idx]:
                sync_start = max(max_arr, task_tw_lower[t_idx])
                # Score: Low is better (Cost)
                # Components: Travel time, HP waste, and Base usage
                total_travel = sum(c['travel'] for c in current_coalition)
                hp_waste = current_hp - task_hp_req[t_idx]
                score = (total_travel * 2.0) + (hp_waste * 0.01) + (sync_start * 0.5)
                coalitions.append({'tugs': [c['id'] for c in current_coalition], 'start': sync_start, 'score': score})
        
        if coalitions:
            coalitions.sort(key=lambda x: x['score'])
            best_c = coalitions[0]
            # Regret is the difference between best and second best (or a fixed bonus if only one exists)
            regret = (coalitions[1]['score'] - best_c['score']) if len(coalitions) > 1 else 5.0
            # Priority combines urgency and regret
            priority = regret + (10.0 * (1.0 - (task_tw_upper[t_idx] - best_c['start'])/horizon))
            task_candidates.append({'op': AppendTaskOperator(best_c['tugs'], tid, best_c['start']), 'priority': priority})

    if not task_candidates:
        return None, {}

    # 5. Return the operator with the highest regret/urgency priority
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    return task_candidates[0]['op'], {}