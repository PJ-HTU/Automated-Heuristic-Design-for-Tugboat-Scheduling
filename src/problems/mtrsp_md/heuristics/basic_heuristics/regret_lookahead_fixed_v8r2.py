from src.problems.mtrsp_md.components import *
import math

def regret_lookahead_fixed_v8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Lookahead Regret-Based Collaborative Heuristic (LRCH) - Fixed Version.
    Ensures feasibility by rigorous state tracking and multi-constraint validation.
    """
    
    # 1. Data Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, {}

    # 2. Accurate Tugboat State Tracking
    # We must calculate current fuel and time exactly as the model does
    tug_states = []
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if route:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for t_id in route:
                # Travel to task
                travel_key = f"{prev_node}_{t_id}"
                travel_time = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_time * tug_beta[k] * tug_hp[k]
                
                # Task Service
                curr_time = current_sol.task_start_times[t_id]
                curr_fuel += task_service_time[t_id-1] * tug_alpha[k] * tug_hp[k]
                curr_time += task_service_time[t_id-1]
                prev_node = str(t_id)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'hp': tug_hp[k], 'base': home_base, 'is_new': len(route) == 0
        })

    # 3. Candidate Evaluation
    task_candidates = []
    # Sort uncompleted tasks by urgency (earliest deadline first)
    uncompleted.sort(key=lambda t: task_tw_upper[t-1])
    eval_pool = uncompleted[:12] 

    for task_id in eval_pool:
        t_idx = task_id - 1
        potential_tugs = []
        
        for ts in tug_states:
            k = ts['id']
            # C7: Base Capacity Check (only if tugboat hasn't left base yet)
            if ts['is_new'] and base_usage[ts['base']] >= base_cap[abs(ts['base']) - 1]:
                continue
            
            # C12/C13: Time Propagation
            travel_key = f"{ts['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arr_time = ts['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # C10: Time Window
            if start_time > task_tw_upper[t_idx]: continue
            
            # C11: Planning Horizon & Return-to-Base Feasibility
            finish_time = start_time + task_service_time[t_idx]
            b_dest = num_tasks + abs(ts['base'])
            return_key = f"{task_id}_{b_dest}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            if finish_time + return_travel_time > planning_horizon: continue
            
            # C14: Fuel Capacity (Cumulative check)
            fuel_to_task = time_matrix[travel_key] * tug_beta[k] * tug_hp[k]
            fuel_service = task_service_time[t_idx] * tug_alpha[k] * tug_hp[k]
            fuel_return = return_travel_time * tug_beta[k] * tug_hp[k]
            
            total_projected_fuel = ts['fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_projected_fuel > tug_fuel_cap[k]: continue
            
            potential_tugs.append({
                'k': k, 'start': start_time, 'cost': fuel_to_task + fuel_service, 'hp': ts['hp']
            })
            
        # Coalition Building (Greedy approach to meet HP requirement)
        if not potential_tugs: continue
        potential_tugs.sort(key=lambda x: x['cost'])
        
        options = []
        for start_idx in range(min(len(potential_tugs), 4)):
            coalition = []
            c_hp = 0.0
            c_start = 0.0
            c_cost = 0.0
            for i in range(start_idx, len(potential_tugs)):
                t = potential_tugs[i]
                coalition.append(t['k'])
                c_hp += t['hp']
                c_start = max(c_start, t['start'])
                c_cost += t['cost']
                
                if c_hp >= task_min_hp[t_idx]:
                    if len(coalition) <= task_max_tugs[t_idx]:
                        options.append({'tugs': coalition, 'start': c_start, 'cost': c_cost})
                    break
        
        if options:
            options.sort(key=lambda x: x['cost'])
            best = options[0]
            # Calculate Regret (Cost difference to 2nd best coalition)
            regret = (options[1]['cost'] - best['cost']) if len(options) > 1 else 1000.0
            
            # Heuristic Score: Regret + Urgency - HP Waste
            urgency = (planning_horizon - task_tw_upper[t_idx]) / planning_horizon
            total_hp = sum(tug_hp[k] for k in best['tugs'])
            hp_waste = (total_hp - task_min_hp[t_idx]) * 0.05
            
            score = (regret * 1.2) + (urgency * 500.0) - hp_waste
            task_candidates.append((score, best, task_id))

    if not task_candidates:
        return None, {}

    # 4. Selection
    task_candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_move, best_task_id = task_candidates[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_move['tugs'],
        task_id=best_task_id,
        start_time=best_move['start']
    ), {}