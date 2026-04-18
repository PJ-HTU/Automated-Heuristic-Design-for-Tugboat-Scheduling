from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def cluster_temporal_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatiotemporal Cluster-Aware Heuristic (SCAH).
    
    Focuses on spatial task density and look-ahead flexibility to complement urgency-based methods.
    It prioritizes tasks that are central to uncompleted clusters and uses a multi-factor
    scoring system for tugboat coalition selection.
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
    task_tugboats = current_sol.task_tugboats
    routes = current_sol.routes
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Spatial Density Analysis (Look-ahead)
    # Calculate how many other uncompleted tasks are "near" each candidate task
    task_density = {}
    avg_travel = sum(time_matrix.values()) / len(time_matrix) if time_matrix else 1.0
    for t1 in uncompleted:
        density = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            dist = time_matrix.get(f"{t1}_{t2}", avg_travel * 2)
            if dist < avg_travel: # Proximity threshold
                density += 1
        task_density[t1] = density

    # 4. Tugboat Status & Base Loads
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
        tug_states.append({'id': k, 'node': prev if routes[k] else c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': home_base, 'hp': tug_hp[k]})

    # 5. Task Selection with Compatibility Filtering
    best_op = None
    max_score = -float('inf')
    
    # Sort primarily by density (spatial importance) and secondarily by urgency
    uncompleted.sort(key=lambda x: (-task_density[x], task_tw_upper[x-1]))
    
    for tid in uncompleted[:15]: # Focused search on top candidates
        t_idx = tid - 1
        potential_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr = tug['time'] + time_matrix[tk]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            # Return path and fuel check
            ret_node = num_tasks + abs(tug['b_id'])
            rk = f"{tid}_{ret_node}"
            if rk not in time_matrix: continue
            
            f_trip = (time_matrix[tk] * tug_betas[k] * tug_hp[k]) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                     (time_matrix[rk] * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + f_trip <= tug_fuel_cap[k] and start + task_durations[t_idx] + time_matrix[rk] <= horizon:
                potential_tugs.append({
                    'id': k, 'hp': tug['hp'], 'arr': arr, 
                    'travel': time_matrix[tk], 'base_id': tug['b_id']
                })
        
        if not potential_tugs: continue

        # Build Coalition: Preference for HP efficiency and base diversity
        potential_tugs.sort(key=lambda x: (x['travel'], -x['hp']))
        selected = []
        curr_hp = 0.0
        max_arr = 0.0
        for pt in potential_tugs:
            if len(selected) >= task_max_vessels[t_idx]: break
            selected.append(pt)
            curr_hp += pt['hp']
            max_arr = max(max_arr, pt['arr'])
            if curr_hp >= task_hp_req[t_idx]: break
        
        if curr_hp < task_hp_req[t_idx]: continue
        
        # Scoring
        actual_start = max(max_arr, task_tw_lower[t_idx])
        urgency = 1.0 - (task_tw_upper[t_idx] - actual_start) / horizon
        density_bonus = task_density[tid] / max(task_density.values() + [1])
        
        # Tug suitability: How many of the available tugboats are we using?
        # High compatibility tasks are less "risky" to delay.
        compatibility_risk = 1.0 / (len(potential_tugs) + 0.1)
        
        # Fuel/Time Efficiency
        avg_travel = sum(s['travel'] for s in selected) / len(selected)
        efficiency = 1.0 - (avg_travel / (horizon / 4))
        
        score = (8.0 * urgency) + (4.0 * density_bonus) + (10.0 * compatibility_risk) + (2.0 * efficiency)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[s['id'] for s in selected],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}