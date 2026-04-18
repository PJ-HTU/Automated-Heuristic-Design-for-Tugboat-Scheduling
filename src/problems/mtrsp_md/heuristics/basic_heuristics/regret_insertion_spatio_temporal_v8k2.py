import math
from typing import List, Dict, Union, Tuple

def regret_insertion_spatio_temporal_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Regret-Based Spatio-Temporal Insertion Heuristic for MTRSP-MB.
    Prioritizes tasks based on the 'regret' of not assigning them to their best available tugboat coalition.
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

    # 2. Reconstruct Current State of Tugboats
    tug_states = []
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = home_base
        
        if route:
            base_usage[home_base] += 1
            prev_node = home_base
            for node in route:
                # Transit
                tk = f"{prev_node}_{node}"
                transit_t = time_matrix.get(tk, 0.0)
                curr_fuel += transit_t * tug_beta[k] * tug_hp[k]
                # Service
                curr_fuel += service_time[node-1] * tug_alpha[k] * tug_hp[k]
                curr_time = current_sol.task_start_times[node] + service_time[node-1]
                prev_node = node
            curr_node = route[-1]
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'base': home_base, 'hp': tug_hp[k]
        })

    # 3. Evaluate Potential Assignments for each Uncompleted Task
    task_candidates = []
    
    # Limit search to a manageable subset of uncompleted tasks to maintain performance
    uncompleted.sort(key=lambda x: tw_upper[x-1])
    eval_limit = min(len(uncompleted), 15)
    
    for task_id in uncompleted[:eval_limit]:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        
        # Find all feasible tugboats for this task
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            # Base Capacity Check
            if not current_sol.routes[k] and base_usage[tug['base']] >= base_cap[abs(tug['base']) - 1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, tw_lower[t_idx])
            if start_time > tw_upper[t_idx]: continue
            
            # Return Feasibility
            dest_node = num_tasks + abs(tug['base'])
            ret_key = f"{task_id}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            finish_time = start_time + service_time[t_idx]
            if finish_time + time_matrix[ret_key] > planning_horizon: continue
            
            # Fuel Feasibility
            f_in = time_matrix[travel_key] * tug_beta[k] * tug['hp']
            f_srv = service_time[t_idx] * tug_alpha[k] * tug['hp']
            f_out = time_matrix[ret_key] * tug_beta[k] * tug['hp']
            if tug['fuel'] + f_in + f_srv + f_out > tug_fuel_cap[k]: continue
            
            # Score for this tug: combination of arrival time and cost
            tug_score = start_time * 0.7 + (f_in + f_srv) * 0.3
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'start': start_time, 
                'score': tug_score, 'arr': arr_time
            })
            
        if not feasible_tugs: continue
        
        # Sort tugs by score (lower is better)
        feasible_tugs.sort(key=lambda x: x['score'])
        
        # Build potential coalitions (Best and Second Best for Regret)
        coalitions = []
        # We use a simple sliding window/greedy approach to find the best and second best coalitions
        for start_idx in range(min(len(feasible_tugs), 5)):
            current_coalition = []
            cum_hp = 0
            max_start = 0
            total_score = 0
            
            for j in range(start_idx, len(feasible_tugs)):
                t = feasible_tugs[j]
                current_coalition.append(t['id'])
                cum_hp += t['hp']
                max_start = max(max_start, t['start'])
                total_score += t['score']
                
                if cum_hp >= req_hp:
                    if len(current_coalition) <= task_max_tugs[t_idx]:
                        # Re-verify max_start against TW upper
                        if max_start <= tw_upper[t_idx]:
                            coalitions.append({
                                'tugs': current_coalition,
                                'start': max_start,
                                'val': total_score / (cum_hp / req_hp) # Normalized by HP efficiency
                            })
                    break
        
        if coalitions:
            coalitions.sort(key=lambda x: x['val'])
            best_val = coalitions[0]['val']
            regret = coalitions[1]['val'] - best_val if len(coalitions) > 1 else 1000.0
            # Weight regret by task urgency
            urgency = 1.0 / (tw_upper[t_idx] - tw_lower[t_idx] + 0.1)
            task_candidates.append({
                'task_id': task_id,
                'op': AppendTaskOperator(coalitions[0]['tugs'], task_id, coalitions[0]['start']),
                'regret_score': regret * (1.0 + urgency)
            })

    # 4. Return the operator for the task with the highest regret
    if task_candidates:
        task_candidates.sort(key=lambda x: x['regret_score'], reverse=True)
        return task_candidates[0]['op'], algorithm_data

    return None, algorithm_data