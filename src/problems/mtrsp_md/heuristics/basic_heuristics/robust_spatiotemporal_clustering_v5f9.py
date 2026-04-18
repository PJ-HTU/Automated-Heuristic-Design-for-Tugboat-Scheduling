from src.problems.mtrsp_md.components import *
import math

def robust_spatiotemporal_clustering_v5f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatio-Temporal Clustering Heuristic (STCH) - Version v5f9.
    Fixed feasibility issues regarding fuel calculation, base capacity, and node indexing.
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

    # 3. Calculate Current State of Tugboats (Strict Feasibility Tracking)
    tug_states = []
    # Base capacity: count how many tugboats have already departed from each base
    base_departure_counts = {b_idx: 0 for b_idx in range(1, len(base_caps) + 1)}
    
    for k in range(num_tugboats):
        home_base_idx = abs(tug_bases[k]) # tug_bases are -1, -2...
        route = current_sol.routes[k]
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(tug_bases[k]) # Start at origin node (negative)
        
        if route:
            base_departure_counts[home_base_idx] += 1
            prev_node = str(tug_bases[k])
            for tid in route:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += (t_travel * tug_betas[k] * tug_hp[k])
                # Service task
                c_time = task_start_times[tid] + task_durations[t_idx]
                c_fuel += (task_durations[t_idx] * tug_alphas[k] * tug_hp[k])
                prev_node = str(tid)
            c_node = prev_node
        
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel_used': c_fuel,
            'base_idx': home_base_idx, 'home_base_node': tug_bases[k],
            'hp': tug_hp[k], 'is_idle': not route
        })

    # 4. Spatio-Temporal Density (Prioritize bottleneck tasks)
    task_density = {}
    for t1 in uncompleted:
        count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Temporal overlap check
            overlap = max(0, min(task_tw_upper[t1-1], task_tw_upper[t2-1]) - max(task_tw_lower[t1-1], task_tw_lower[t2-1]))
            if overlap >= 0:
                # Spatial proximity
                dist = time_matrix.get(f"{t1}_{t2}", 99.0)
                if dist < 1.5: count += 1
        task_density[t1] = count

    # 5. Candidate Evaluation
    best_op = None
    best_score = -float('inf')
    
    # Sort by urgency (TW Upper) and density
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_density[x]))
    
    for tid in uncompleted[:20]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['k']
            # C7/C8: Base Capacity Check (only if tugboat is starting its first task)
            if tug['is_idle'] and base_departure_counts[tug['base_idx']] >= base_caps[tug['base_idx']-1]:
                continue
            
            # C12/C13: Time Propagation & Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arr_time = max(tug['time'] + travel_time, task_tw_lower[t_idx])
            
            # C10: Time Window
            if arr_time > task_tw_upper[t_idx]: continue
            
            # C11: Return Path & Planning Horizon
            # Base b origin is b (negative), destination is n - b (positive)
            dest_node = num_tasks - tug['home_base_node'] 
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_travel_time = time_matrix[ret_key]
            finish_time = arr_time + task_durations[t_idx]
            if finish_time + ret_travel_time > horizon: continue
            
            # C14: Comprehensive Fuel Check
            transit_fuel = (travel_time * tug_betas[k] * tug['hp']) + (ret_travel_time * tug_betas[k] * tug['hp'])
            service_fuel = (task_durations[t_idx] * tug_alphas[k] * tug['hp'])
            
            # Note: We subtract the 'previous' return path fuel if the tugboat was already assigned tasks,
            # but for simplicity and safety, we check if current_fuel + new_segment + return_home <= capacity
            if tug['fuel_used'] + transit_fuel + service_fuel > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'k': k, 'hp': tug['hp'], 'arr': arr_time, 'travel': travel_time
            })

        if not feasible_tugs: continue
        
        # Collaborative Selection (Greedy HP)
        feasible_tugs.sort(key=lambda x: (x['arr'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        req_start_time = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            req_start_time = max(req_start_time, ft['arr'])
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Final requirements check
        if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
            # Scoring: Priority to urgent, high-density tasks with low travel impact
            efficiency = current_hp / (task_hp_req[t_idx] + 1e-6)
            score = (task_density[tid] * 5.0) - (req_start_time * 2.0) - (len(selected_tugs) * 1.0)
            
            if score > best_score:
                best_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=[st['k'] for st in selected_tugs],
                    task_id=tid,
                    start_time=req_start_time
                )

    return best_op, {}