from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_regret_h9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-Informed Heuristic (STRIH) - Version h9m2
    
    Strategy:
    1. Evaluates 'Regret' for tasks by looking at the cost difference between the 
       best and second-best tugboat assignments.
    2. Uses a 'Deadhead Ratio' to penalize inefficient spatial movements.
    3. Prioritizes 'Bottleneck Tasks' identified by limited horsepower-window overlaps.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_low = problem_state['task_time_window_lower']
    task_tw_up = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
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

    # 3. Calculate Tugboat States and Base Loadings
    tug_states = []
    base_load = {b_idx: 0 for b_idx in range(len(base_caps))}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_load[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_tm = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_tm * tug_betas[k] + task_durations[tid-1] * tug_alphas[k]) * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k]
        })

    task_evaluations = []

    # 4. Multi-Tug Coalition Evaluation with Regret Logic
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['k']
            # Base Departure Capacity
            if len(routes[k]) == 0 and base_load[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Reachability and Timing
            tk_in = f"{tug['node']}_{tid}"
            if tk_in not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk_in]
            start_time = max(arr_time, task_tw_low[t_idx])
            if start_time > task_tw_up[t_idx]: continue
            
            # Return Feasibility
            dest_node = num_tasks + abs(tug['b_id'])
            tk_out = f"{tid}_{dest_node}"
            if tk_out not in time_matrix: continue
            
            ret_time = time_matrix[tk_out]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel Calculus
            f_in = time_matrix[tk_in] * tug_betas[k] * tug['hp']
            f_srv = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_out = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_in + f_srv + f_out > tug_fuel_cap[k]: continue
            
            # Deadhead ratio: (Travel Time) / (Service Time)
            deadhead = (time_matrix[tk_in] + ret_time) / (task_durations[t_idx] + 0.1)
            
            feasible_tugs_for_task.append({
                'k': k, 'hp': tug['hp'], 'arr': arr_time, 
                'marginal_cost': f_in + f_srv, 'deadhead': deadhead
            })

        if not feasible_tugs_for_task: continue

        # Sort tugs by efficiency (cost per HP)
        feasible_tugs_for_task.sort(key=lambda x: x['marginal_cost'] / (x['hp'] + 0.1))
        
        # Find best coalition
        best_coalition = None
        second_best_cost = float('inf')
        
        # Check potential coalitions (heuristic search)
        coalition_options = []
        for r in range(1, min(len(feasible_tugs_for_task), task_max_tugs[t_idx]) + 1):
            # Sample combinations to maintain speed
            combos = list(combinations(feasible_tugs_for_task[:max(r, 6)], r))
            for combo in combos:
                if sum(c['hp'] for c in combo) >= task_hp_req[t_idx]:
                    s_start = max(max(c['arr'] for c in combo), task_tw_low[t_idx])
                    if s_start <= task_tw_up[t_idx]:
                        c_cost = sum(c['marginal_cost'] for c in combo)
                        avg_dh = sum(c['deadhead'] for c in combo) / r
                        coalition_options.append({'tugs': [c['k'] for c in combo], 'start': s_start, 'cost': c_cost, 'dh': avg_dh})

        if not coalition_options: continue
        
        coalition_options.sort(key=lambda x: x['cost'])
        best_c = coalition_options[0]
        second_cost = coalition_options[1]['cost'] if len(coalition_options) > 1 else best_c['cost'] * 1.5
        
        # Regret is the penalty of not picking the best coalition for this task
        regret = second_cost - best_c['cost']
        
        # Urgency: normalized deadline
        urgency = (horizon - task_tw_up[t_idx]) / horizon
        
        # Scoring: High regret, high urgency, low deadhead ratio
        score = (regret * 0.5) + (urgency * 500.0) - (best_c['dh'] * 100.0)
        
        task_evaluations.append({
            'op': AppendTaskOperator(tugboat_ids=best_c['tugs'], task_id=tid, start_time=best_c['start']),
            'score': score
        })

    # 5. Return the highest scoring proposal
    if not task_evaluations:
        return None, {}
        
    task_evaluations.sort(key=lambda x: x['score'], reverse=True)
    return task_evaluations[0]['op'], {}