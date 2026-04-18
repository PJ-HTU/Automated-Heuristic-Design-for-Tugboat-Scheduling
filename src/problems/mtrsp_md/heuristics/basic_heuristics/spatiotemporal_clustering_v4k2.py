from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatiotemporal_clustering_v4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Clustering Heuristic (STCH) - Version v4k2
    
    This heuristic focuses on "bottleneck zones"—clusters of tasks that are close 
    geographically and temporally. It prioritizes tasks that, if delayed, would 
    conflict with the most other potential tasks.
    """
    
    # 1. Data Extraction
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
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Tugboat Availability and Base Loads
    tug_states = []
    base_load = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if current_sol.routes[k]:
            base_load[home_base] += 1
            prev = str(home_base)
            for tid in current_sol.routes[k]:
                travel_key = f"{prev}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += (t_travel * tug_betas[k] * tug_hp[k])
                c_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel_used': c_fuel,
            'base': home_base, 'hp': tug_hp[k], 'is_idle': not current_sol.routes[k]
        })

    # 4. Calculate Spatial-Temporal Density for Uncompleted Tasks
    # This identifies "Hotspots" where many tasks compete for the same resources
    task_density = {}
    for t1 in uncompleted:
        count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check for temporal overlap
            overlap = max(0, min(task_tw_upper[t1-1], task_tw_upper[t2-1]) - max(task_tw_lower[t1-1], task_tw_lower[t2-1]))
            if overlap > 0:
                # Check for spatial proximity (travel time < 1 hour)
                if time_matrix.get(f"{t1}_{t2}", 999) < 1.0:
                    count += 1
        task_density[t1] = count

    # 5. Candidate Evaluation
    best_op = None
    best_score = -float('inf')
    
    # Sort primarily by urgency and density
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_density[x]))
    
    for tid in uncompleted[:15]: # Look at top 15 most "critical" tasks
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['k']
            # Base capacity check
            if tug['is_idle'] and base_load[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability check
            tk_key = f"{tug['node']}_{tid}"
            if tk_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['base'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            fuel_req = (time_matrix[tk_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel_used'] + fuel_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'k': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel': time_matrix[tk_key], 'base': tug['base']
            })

        if not feasible_tugs: continue
        
        # Collaborative Selection: Greedy by HP efficiency and travel time
        feasible_tugs.sort(key=lambda x: (x['travel'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring Logic
        actual_start = max(max_arr, task_tw_lower[t_idx])
        
        # A: Density/Conflict Score (Higher density = higher priority)
        conflict_score = task_density[tid] * 2.0
        
        # B: Opportunity Cost (Narrow window + high HP is risky)
        window_width = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.1
        opp_cost = (task_hp_req[t_idx] / window_width) * 0.5
        
        # C: Temporal Slack (How much time is left before deadline)
        slack_score = 10.0 * (1.0 - (task_tw_upper[t_idx] - actual_start) / horizon)
        
        # D: Spatial Efficiency (Travel time penalty)
        avg_travel = sum(st['travel'] for st in selected_tugs) / len(selected_tugs)
        spatial_penalty = (avg_travel / (horizon / 4)) * 5.0
        
        total_score = conflict_score + opp_cost + slack_score - spatial_penalty
        
        if total_score > best_score:
            best_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[st['k'] for st in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}