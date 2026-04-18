from src.problems.mtrsp_md.components import *
import math

def spatio_temporal_clustering_balance_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Clustering and Resource Balancing (STCRB) Heuristic.
    Focuses on competitive density (overlap of tasks) and arrival synchronization.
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

    # 3. Calculate Task Competitive Density (Look-ahead)
    # How many tasks overlap in time with each uncompleted task?
    task_density = {}
    for t1 in uncompleted:
        overlap_count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check if time windows overlap
            if max(task_tw_lower[t1-1], task_tw_lower[t2-1]) <= min(task_tw_upper[t1-1], task_tw_upper[t2-1]):
                overlap_count += 1
        task_density[t1] = overlap_count

    # 4. Map Tugboat States and Base Loads
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'b_id': home_base, 'hp': tug_hp[k]
        })

    # 5. Evaluate Candidates
    best_op = None
    max_composite_score = -float('inf')
    
    # Sort by density (high density first) and then by urgency
    uncompleted.sort(key=lambda x: (-task_density[x], task_tw_upper[x-1]))
    
    for tid in uncompleted[:25]: # Broader search window
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability check
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Mission feasibility (Return to home base)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            total_mission_fuel = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                                 (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                                 (ret_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + total_mission_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'dist_from_home': time_matrix[travel_key],
                'sync_cost': abs(arr_time - task_tw_lower[t_idx])
            })

        if not feasible_tugs: continue

        # Greedy Coalition Building with Synchronization Focus
        # Sort tugs by how well they fit the time window and their efficiency
        feasible_tugs.sort(key=lambda x: (x['sync_cost'], x['dist_from_home']))
        
        selected_tugs = []
        acc_hp = 0.0
        latest_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            latest_arr = max(latest_arr, ft['arr'])
            if acc_hp >= task_hp_req[t_idx]: break
            
        if acc_hp < task_hp_req[t_idx]: continue
        
        # Calculate Scoring Components
        actual_start = max(latest_arr, task_tw_lower[t_idx])
        
        # 1. Density/Bottleneck Score: High priority for tasks in crowded time-slots
        density_score = 4.0 * (task_density[tid] / (num_tasks + 1))
        
        # 2. Synchronization Penalty: Variance in arrival times wastes tugboat time
        sync_penalty = 0.0
        if len(selected_tugs) > 1:
            mean_arr = sum(t['arr'] for t in selected_tugs) / len(selected_tugs)
            sync_penalty = sum(abs(t['arr'] - mean_arr) for t in selected_tugs) / len(selected_tugs)

        # 3. Spatial Locality: Prefer tugboats closer to their current node/base
        spatial_score = -1.5 * (sum(t['dist_from_home'] for t in selected_tugs) / len(selected_tugs))
        
        # 4. Urgency Score
        urgency_score = 6.0 * (1.0 - (task_tw_upper[t_idx] - actual_start) / horizon)

        # 5. Base Balance
        balance_penalty = 0.0
        for st in selected_tugs:
            if not routes[st['id']]:
                b_idx = abs(tug_states[st['id']]['b_id']) - 1
                balance_penalty += 2.0 * (base_usage[tug_states[st['id']]['b_id']] / base_caps[b_idx])

        total_score = density_score + urgency_score + spatial_score - (0.5 * sync_penalty) - balance_penalty
        
        if total_score > max_composite_score:
            max_composite_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}