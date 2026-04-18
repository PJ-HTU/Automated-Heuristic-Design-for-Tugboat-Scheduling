import math
from typing import List, Dict, Union, Tuple

def temporal_slack_regret_h7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal-Slack-Aware Regret Heuristic for MTRSP-MB.
    Focuses on identifying tasks with limited assignment flexibility and 
    preserving high-horsepower resources for future demands.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Current State Reconstruction
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    vessel_states = []
    for k in range(num_tugboats):
        b_id = tug_base[k]
        route = current_sol.routes[k]
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = b_id
        
        if route:
            base_usage[b_id] += 1
            prev = b_id
            for node in route:
                t_idx = node - 1
                # Transit
                tk = f"{prev}_{node}"
                dist_t = time_matrix.get(tk, 0.0)
                curr_fuel += dist_t * tug_beta[k] * tug_hp[k]
                # Service
                curr_fuel += service_time[t_idx] * tug_alpha[k] * tug_hp[k]
                curr_time = current_sol.task_start_times[node] + service_time[t_idx]
                prev = node
            curr_node = prev
            
        vessel_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'base': b_id, 'hp': tug_hp[k]
        })

    # 3. Evaluate Task Candidates with Regret-like Logic
    task_scores = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            v = vessel_states[k]
            b_idx = abs(v['base']) - 1
            
            # Base Capacity check
            if not current_sol.routes[k] and base_usage[v['base']] >= base_cap[b_idx]:
                continue
                
            # Reachability
            tk = f"{v['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr_t = v['time'] + time_matrix[tk]
            start_t = max(arr_t, tw_lower[t_idx])
            if start_t > tw_upper[t_idx]: continue
            
            # Return feasibility
            dest_node = num_tasks + abs(v['base'])
            ret_tk = f"{tid}_{dest_node}"
            if ret_tk not in time_matrix: continue
            
            finish_t = start_t + service_time[t_idx]
            if finish_t + time_matrix[ret_tk] > planning_horizon: continue
            
            # Fuel feasibility
            f_req = (time_matrix[tk] * tug_beta[k] * v['hp']) + \
                    (service_time[t_idx] * tug_alpha[k] * v['hp']) + \
                    (time_matrix[ret_tk] * tug_beta[k] * v['hp'])
            
            if v['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Calculate "Cost" for this tugboat: normalized arrival + HP waste
            hp_waste = max(0, v['hp'] - task_min_hp[t_idx]) / max(1, v['hp'])
            cost = (start_t / planning_horizon) + 0.5 * hp_waste
            feasible_tugs.append({'id': k, 'cost': cost, 'start': start_t, 'hp': v['hp']})

        if not feasible_tugs: continue
        
        # Sort by cost to find best coalition
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        # Build best coalition
        coalition = []
        c_hp = 0.0
        c_start = 0.0
        for ft in feasible_tugs:
            coalition.append(ft['id'])
            c_hp += ft['hp']
            c_start = max(c_start, ft['start'])
            if c_hp >= task_min_hp[t_idx] or len(coalition) >= task_max_tugs[t_idx]:
                break
        
        if c_hp >= task_min_hp[t_idx] and len(coalition) <= task_max_tugs[t_idx]:
            # Calculate Task Priority Score
            # Urgency: Time window tightness
            urgency = 1.0 - (tw_upper[t_idx] - tw_lower[t_idx]) / planning_horizon
            # Resource Scarcity: How many tugs can actually reach this?
            scarcity = 1.0 / (len(feasible_tugs) + 1)
            
            combined_score = 5.0 * urgency + 3.0 * scarcity - (c_start / planning_horizon)
            task_scores.append({
                'tid': tid, 
                'tugs': coalition, 
                'start': c_start, 
                'score': combined_score
            })

    if not task_scores:
        return None, algorithm_data

    # 4. Select task with highest priority score
    task_scores.sort(key=lambda x: x['score'], reverse=True)
    best = task_scores[0]
    
    # Final safety check for collaborative start time feasibility
    t_idx = best['tid'] - 1
    for t_id in best['tugs']:
        dest_node = num_tasks + abs(tug_base[t_id])
        if best['start'] + service_time[t_idx] + time_matrix[f"{best['tid']}_{dest_node}"] > planning_horizon:
            # If the coalition start time push makes it infeasible for any member, skip
            return None, algorithm_data

    return AppendTaskOperator(
        tugboat_ids=best['tugs'],
        task_id=best['tid'],
        start_time=best['start']
    ), algorithm_data