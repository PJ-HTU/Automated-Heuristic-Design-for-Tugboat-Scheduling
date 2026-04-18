from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def regret_lookahead_v2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Lookahead Regret-Based Collaborative Heuristic (LRCH)
    
    This heuristic prioritizes tasks based on 'regret'—the cost of missing the current 
    best assignment—while preserving high-horsepower tugboats for demanding tasks.
    """
    
    # 1. Data Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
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

    # 2. Pre-calculate Tugboat States
    tug_states = []
    base_usage = {b: 0 for b in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        b_id = tug_base[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(b_id)
        
        if route:
            base_usage[b_id] += 1
            prev = str(b_id)
            for t_id in route:
                curr_fuel += time_matrix.get(f"{prev}_{t_id}", 0.0) * tug_beta[k] * tug_hp[k]
                curr_fuel += task_service_time[t_id-1] * tug_alpha[k] * tug_hp[k]
                curr_time = current_sol.task_start_times[t_id] + task_service_time[t_id-1]
                prev = str(t_id)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'hp': tug_hp[k], 'base': b_id, 'idle': len(route) == 0
        })

    # 3. Evaluate Candidates and Calculate Regret
    task_candidates = []
    
    # We look at a subset of tasks to keep regret calculation efficient
    uncompleted.sort(key=lambda t: task_tw_upper[t-1])
    eval_pool = uncompleted[:15] 

    for task_id in eval_pool:
        t_idx = task_id - 1
        feasible_coalitions = []
        
        # Find all individual tugboat feasibilities for this task
        potential_tugs = []
        for ts in tug_states:
            k = ts['id']
            # Base Capacity check
            if ts['idle'] and base_usage[ts['base']] >= base_cap[abs(ts['base']) - 1]:
                continue
                
            tk_to_s = f"{ts['node']}_{task_id}"
            if tk_to_s not in time_matrix: continue
            
            arr = ts['time'] + time_matrix[tk_to_s]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            # Return check
            b_dest = num_tasks + abs(ts['base'])
            tk_back = f"{task_id}_{b_dest}"
            if tk_back not in time_matrix: continue
            
            finish = start + task_service_time[t_idx]
            if finish + time_matrix[tk_back] > planning_horizon: continue
            
            # Fuel check
            fuel_req = (time_matrix[tk_to_s] * tug_beta[k] * tug_hp[k]) + \
                       (task_service_time[t_idx] * tug_alpha[k] * tug_hp[k]) + \
                       (time_matrix[tk_back] * tug_beta[k] * tug_hp[k])
            if ts['fuel'] + fuel_req > tug_fuel_cap[k]: continue
            
            potential_tugs.append({
                'k': k, 'start': start, 'cost': fuel_req, 'hp': ts['hp']
            })
            
        # Form possible coalitions (simplified search)
        potential_tugs.sort(key=lambda x: x['cost'])
        # Try to find at least 2 best coalition options to calculate regret
        best_options = []
        
        # Heuristic search for coalitions: Greedy by cost
        for start_idx in range(min(len(potential_tugs), 5)):
            current_coalition = []
            c_hp = 0.0
            c_start = 0.0
            c_cost = 0.0
            for i in range(start_idx, len(potential_tugs)):
                t = potential_tugs[i]
                current_coalition.append(t['k'])
                c_hp += t['hp']
                c_start = max(c_start, t['start'])
                c_cost += t['cost']
                if c_hp >= task_min_hp[t_idx]:
                    if len(current_coalition) <= task_max_tugs[t_idx]:
                        best_options.append({'tugs': current_coalition, 'start': c_start, 'cost': c_cost})
                    break
            if len(best_options) >= 5: break

        if best_options:
            best_options.sort(key=lambda x: x['cost'])
            best = best_options[0]
            # Regret is difference to 2nd best, or a fixed penalty if no 2nd best exists
            regret = (best_options[1]['cost'] - best['cost']) if len(best_options) > 1 else 500.0
            
            # Adjust score by HP matching (don't waste big tugs on small tasks)
            total_coalition_hp = sum(tug_hp[k] for k in best['tugs'])
            hp_waste_penalty = (total_coalition_hp - task_min_hp[t_idx]) * 0.1
            
            # Urgency factor
            urgency = (planning_horizon - task_tw_upper[t_idx]) / planning_horizon
            
            combined_score = (regret * 1.5) + (urgency * 1000.0) - hp_waste_penalty
            task_candidates.append((combined_score, best, task_id))

    if not task_candidates:
        return None, {}

    # 4. Return the best task based on Regret and Urgency
    task_candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_move, best_task_id = task_candidates[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_move['tugs'],
        task_id=best_task_id,
        start_time=best_move['start']
    ), {}