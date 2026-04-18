from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_bottleneck_a9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Bottleneck-Aware Heuristic (STBA).
    
    Focuses on identifying 'stranded' tasks—those with limited reachability due to 
    spatial constraints and multi-base return requirements—while balancing 
    the opportunity cost of displacing tugboats far from their home bases.
    """
    
    # 1. Extract Problem Data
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

    # 3. Assess Tugboat States and Base Utilization
    tug_states = []
    base_load = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        base_load[home_base] += (1 if len(routes[k]) > 0 else 0)
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        if routes[k]:
            prev = str(home_base)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'home_base': home_base, 'hp': tug_hp[k], 'dist_to_home': 0.0
        })

    # 4. Spatial Reachability Analysis
    # Count how many tugboats can reach each task within its window
    reachability_map = {}
    for tid in uncompleted:
        reach_count = 0
        t_idx = tid - 1
        for tug in tug_states:
            # Check base capacity for idle tugs
            if len(routes[tug['id']]) == 0 and base_load[tug['home_base']] >= base_caps[abs(tug['home_base'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key in time_matrix:
                arr = tug['time'] + time_matrix[travel_key]
                if arr <= task_tw_upper[t_idx]:
                    # Check if return is also possible
                    dest_node = num_tasks + abs(tug['home_base'])
                    if f"{tid}_{dest_node}" in time_matrix:
                        reach_count += 1
        reachability_map[tid] = reach_count

    # 5. Candidate Evaluation
    best_op = None
    best_global_score = -float('inf')
    
    # Sort by urgency and reachability (bottleneck first)
    uncompleted.sort(key=lambda x: (reachability_map[x], task_tw_upper[x-1]))
    
    for tid in uncompleted[:12]: # Look at the most constrained tasks
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            if len(routes[k]) == 0 and base_load[tug['home_base']] >= base_caps[abs(tug['home_base'])-1]:
                continue
            
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[t_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['home_base'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_travel = time_matrix[t_key] * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_return = ret_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            # Opportunity cost: fuel to return home from this task vs current node
            current_ret_key = f"{tug['node']}_{dest_node}" if tug['node'] != str(tug['home_base']) else None
            curr_ret_fuel = time_matrix.get(current_ret_key, 0.0) * tug_betas[k] * tug_hp[k] if current_ret_key else 0.0
            displacement_cost = f_return - curr_ret_fuel
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time,
                'marginal_fuel': f_travel + f_service,
                'displacement': displacement_cost,
                'start_flex': task_tw_upper[t_idx] - start_time
            })

        if not feasible_tugs: continue

        # Find best coalition
        # Sort by marginal fuel efficiency + displacement penalty
        feasible_tugs.sort(key=lambda x: (x['marginal_fuel'] + 0.5 * x['displacement']) / x['hp'])
        
        current_best_coalition = None
        min_score = float('inf')
        
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:8], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Composite coalition score
                c_fuel = sum(c['marginal_fuel'] for c in combo)
                c_disp = sum(c['displacement'] for c in combo)
                # Score: lower is better
                c_score = c_fuel + 0.4 * c_disp 
                
                if c_score < min_score:
                    min_score = c_score
                    current_best_coalition = {
                        'tugs': [c['id'] for c in combo],
                        'start': sync_start,
                        'fuel': c_fuel
                    }

        if current_best_coalition:
            # Global Scoring Logic
            # 1. Reachability Bottleneck: High weight to tasks few tugs can do
            reach_factor = 1.0 / (reachability_map[tid] + 0.5)
            # 2. Urgency: Standard deadline pressure
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            # 3. Efficiency: Fuel cost relative to task requirement
            efficiency = current_best_coalition['fuel'] / (task_hp_req[t_idx] + 1.0)
            
            # Final scoring (Higher is better)
            global_score = (15.0 * reach_factor) + (6.0 * urgency) - (0.01 * efficiency)
            
            if global_score > best_global_score:
                best_global_score = global_score
                best_op = AppendTaskOperator(
                    tugboat_ids=current_best_coalition['tugs'],
                    task_id=tid,
                    start_time=current_best_coalition['start']
                )

    return best_op, {}