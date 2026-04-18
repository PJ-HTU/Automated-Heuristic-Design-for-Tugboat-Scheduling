from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def regret_opportunity_lookahead_x7q2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Factor Regret and Opportunity (MFRO) Heuristic.
    
    This heuristic focuses on minimizing the 'regret' of task assignments and 
    evaluating the opportunity cost of resource utilization.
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

    # 3. Tugboat Status and Global Statistics
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    avg_task_hp = sum(task_hp_req) / num_tasks if num_tasks > 0 else 0
    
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

    # 4. Evaluate Candidates with Regret Logic
    task_candidates = []
    # Sort uncompleted by early deadline to prioritize search
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:15]: # Look at top 15 most urgent tasks
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_req = (time_matrix[travel_key] * tug['beta'] * tug['hp']) + \
                    (task_durations[t_idx] * tug['alpha'] * tug['hp']) + \
                    (ret_time * tug['beta'] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Score this tug specifically for this task
            # Metric: efficiency + spatial centrality (how close to other tasks is the exit?)
            centrality = 0.0
            for other_tid in uncompleted:
                if other_tid == tid: continue
                centrality += time_matrix.get(f"{tid}_{other_tid}", horizon)
            centrality /= max(1, len(uncompleted)-1)
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_req, 'centrality': centrality
            })

        if not feasible_tugs: continue
        
        # Build two best coalitions to calculate regret
        feasible_tugs.sort(key=lambda x: (x['cost'] / x['hp']) + (x['centrality'] * 0.1))
        
        def build_coalition(tugs_list):
            sel, cur_hp, max_a = [], 0.0, 0.0
            for ft in tugs_list:
                if len(sel) >= task_max_vessels[t_idx]: break
                sel.append(ft)
                cur_hp += ft['hp']
                max_a = max(max_a, ft['arr'])
                if cur_hp >= task_hp_req[t_idx]: return sel, max_a, True
            return sel, max_a, False

        best_c, best_arr, best_valid = build_coalition(feasible_tugs)
        if not best_valid: continue
        
        # Regret: compare best with second best (skipping the first tug of the best)
        second_c, second_arr, second_valid = build_coalition(feasible_tugs[1:])
        regret = (second_arr - best_arr) if second_valid else 10.0 # High regret if no 2nd option
        
        # Opportunity Cost: using big tugs on small tasks
        opp_cost = 0.0
        if task_hp_req[t_idx] < avg_task_hp:
            opp_cost = sum(1.0 for t in best_c if t['hp'] > avg_task_hp * 1.5)

        # Scoring
        urgency = 1.0 - (task_tw_upper[t_idx] - max(best_arr, task_tw_lower[t_idx])) / horizon
        score = (regret * 2.0) + (urgency * 8.0) - (opp_cost * 3.0)
        
        task_candidates.append({
            'op': AppendTaskOperator(tugboat_ids=[t['id'] for t in best_c], task_id=tid, start_time=max(best_arr, task_tw_lower[t_idx])),
            'score': score
        })

    if not task_candidates:
        return None, {}

    # Pick the best scored candidate
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}