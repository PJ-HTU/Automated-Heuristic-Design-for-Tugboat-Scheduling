from src.problems.mtrsp_md.components import *
import math

def dynamic_regret_collaborative_k9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Regret-Based Collaborative Heuristic (DRBCH).
    
    This heuristic calculates the 'regret' for each uncompleted task—the difference 
    between the best and second-best possible assignments—to identify critical tasks.
    It combines temporal efficiency with resource-aware coalition building.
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
        return None, algorithm_data

    # 3. Pre-calculate Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                c_fuel += time_matrix.get(travel_key, 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k]
        })

    # 4. Evaluate Tasks using Regret Logic
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new deployments
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id']) - 1]:
                continue
                
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check
            base_dest = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{base_dest}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_in = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_sv = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_out = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_in + f_sv + f_out > tug_fuel_cap[k]: continue
            
            # Efficiency score: prioritize arrival time and fuel
            # We use a normalized cost to compare different tugboats
            eff_score = (early_start / horizon) * 0.7 + (f_in / tug_fuel_cap[k]) * 0.3
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'start': early_start, 'score': eff_score, 'ret_time': ret_time
            })

        if not feasible_tugs: continue
        
        # Build potential coalitions
        # Sort by efficiency score
        feasible_tugs.sort(key=lambda x: x['score'])
        
        possible_coalitions = []
        # Greedy search for top-N best coalitions for this task to find regret
        for start_idx in range(min(len(feasible_tugs), 3)):
            coalition = []
            curr_hp = 0.0
            max_arr = 0.0
            total_score = 0.0
            
            for i in range(start_idx, len(feasible_tugs)):
                t = feasible_tugs[i]
                coalition.append(t['id'])
                curr_hp += t['hp']
                max_arr = max(max_arr, t['arr'])
                total_score += t['score']
                
                if curr_hp >= task_hp_req[t_idx]:
                    if len(coalition) <= task_max_vessels[t_idx]:
                        sync_start = max(max_arr, task_tw_lower[t_idx])
                        # Final feasibility sync
                        if sync_start <= task_tw_upper[t_idx]:
                            valid = True
                            for cid in coalition:
                                b_dest = num_tasks + abs(tug_states[cid]['b_id'])
                                if sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{b_dest}"] > horizon:
                                    valid = False; break
                            if valid:
                                possible_coalitions.append({
                                    'tugs': coalition, 'start': sync_start, 'score': total_score
                                })
                    break
        
        if possible_coalitions:
            possible_coalitions.sort(key=lambda x: x['score'])
            best_c = possible_coalitions[0]
            # Regret = Score of 2nd best - Score of best
            regret = (possible_coalitions[1]['score'] - best_c['score']) if len(possible_coalitions) > 1 else 0.5
            
            # Adjust regret by task urgency and horsepower difficulty
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            hp_difficulty = task_hp_req[t_idx] / sum(tug_hp)
            priority = regret + 0.5 * urgency + hp_difficulty
            
            task_candidates.append({
                'priority': priority, 'op': AppendTaskOperator(best_c['tugs'], tid, best_c['start'])
            })

    # 5. Return the operator with the highest regret/priority
    if not task_candidates:
        return None, algorithm_data
        
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    return task_candidates[0]['op'], algorithm_data