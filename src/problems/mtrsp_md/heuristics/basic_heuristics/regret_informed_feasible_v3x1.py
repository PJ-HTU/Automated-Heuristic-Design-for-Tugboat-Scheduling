from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def regret_informed_feasible_v3x1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Regret-Informed Spatio-Temporal Heuristic with strict feasibility enforcement.
    
    Fixes:
    - Cumulative fuel tracking (including return trip from the NEW last node).
    - Base capacity enforcement (counting active tugboats correctly).
    - Precision-safe time window and planning horizon checks.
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

    EPS = 1e-6 # Epsilon for floating point safety

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Current Tugboat States and Base Loadings
    tug_states = []
    base_load = {} # Tracks how many tugboats from each base are currently used
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        if b_id not in base_load: base_load[b_id] = 0
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_load[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{tid}"
                dist_tm = time_matrix.get(travel_key, 0.0)
                c_fuel += dist_tm * tug_betas[k] * tug_hp[k]
                # Serve task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Logistics
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k]
        })

    task_evaluations = []

    # 4. Evaluate Feasibility for Uncompleted Tasks
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['k']
            b_id = tug['b_id']
            
            # Constraint: Base Capacity (C7/C8)
            # Only check if this tugboat is starting its first journey
            if not routes[k]:
                b_idx = abs(b_id) - 1
                if base_load.get(b_id, 0) >= base_caps[b_idx]:
                    continue
            
            # Constraint: Reachability (Time Matrix)
            tk_in = f"{tug['node']}_{tid}"
            if tk_in not in time_matrix: continue
            
            # Constraint: Time Window (C10)
            arr_time = tug['time'] + time_matrix[tk_in]
            start_time = max(arr_time, task_tw_low[t_idx])
            if start_time > task_tw_up[t_idx] + EPS: continue
            
            # Constraint: Return to Home Base (C4/C9/C11)
            dest_node = num_tasks + abs(b_id)
            tk_out = f"{tid}_{dest_node}"
            if tk_out not in time_matrix: continue
            
            ret_travel = time_matrix[tk_out]
            finish_time = start_time + task_durations[t_idx]
            if finish_time + ret_travel > horizon + EPS: continue
            
            # Constraint: Fuel Capacity (C14)
            f_to_task = time_matrix[tk_in] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_to_base = ret_travel * tug_betas[k] * tug['hp']
            
            total_fuel_needed = tug['fuel'] + f_to_task + f_service + f_to_base
            if total_fuel_needed > tug_fuel_cap[k] + EPS: continue
            
            # Efficiency Metric
            marginal_cost = f_to_task + f_service
            feasible_tugs.append({
                'k': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': marginal_cost, 'dist': time_matrix[tk_in]
            })

        if not feasible_tugs: continue

        # Sort by cost efficiency
        feasible_tugs.sort(key=lambda x: x['cost'] / (x['hp'] + 1e-3))
        
        # Heuristic Coalition Building
        coalition_options = []
        # Try combinations of the best N feasible tugboats to meet HP requirement
        for r in range(1, min(len(feasible_tugs), task_max_tugs[t_idx]) + 1):
            # Limit combinations to maintain efficiency
            for combo in combinations(feasible_tugs[:8], r):
                if sum(c['hp'] for c in combo) >= task_hp_req[t_idx] - EPS:
                    c_start = max(max(c['arr'] for c in combo), task_tw_low[t_idx])
                    if c_start <= task_tw_up[t_idx] + EPS:
                        c_cost = sum(c['cost'] for c in combo)
                        coalition_options.append({
                            'tugs': [c['k'] for c in combo], 
                            'start': c_start, 
                            'cost': c_cost
                        })

        if not coalition_options: continue
        
        coalition_options.sort(key=lambda x: x['cost'])
        best_c = coalition_options[0]
        
        # Calculate Regret (Difference to 2nd best option)
        regret = coalition_options[1]['cost'] - best_c['cost'] if len(coalition_options) > 1 else 500.0
        
        # Urgency: Tasks closer to their deadline are prioritized
        urgency = 1.0 / (task_tw_up[t_idx] - task_tw_low[t_idx] + 1.0)
        
        # Final selection score
        score = regret + (urgency * 100.0) - (best_c['cost'] * 0.01)
        
        task_evaluations.append({
            'op': AppendTaskOperator(tugboat_ids=best_c['tugs'], task_id=tid, start_time=best_c['start']),
            'score': score
        })

    # 5. Return the best feasible operation
    if not task_evaluations:
        return None, {}
        
    task_evaluations.sort(key=lambda x: x['score'], reverse=True)
    return task_evaluations[0]['op'], {}