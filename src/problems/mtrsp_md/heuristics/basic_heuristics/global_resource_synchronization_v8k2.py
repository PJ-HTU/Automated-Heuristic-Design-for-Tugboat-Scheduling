from src.problems.mtrsp_md.components import *
import math

def global_resource_synchronization_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Global Resource-Task Synchronization (GRTS).
    
    Synthesizes bottleneck identification with spatio-temporal efficiency.
    Introduces 'Resource Density' scoring to balance fuel consumption against 
    horsepower delivery, while specifically managing multi-base resource exhaustion.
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
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Filter Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Analyze Current Resource State
    tug_states = []
    base_load = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            base_load[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                curr_fuel += (travel_t * tug_betas[k] * tug_hp[k])
                curr_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'rem_fuel': tug_fuel_cap[k] - curr_fuel
        })

    # 4. Global Candidate Evaluation
    candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for ts in tug_states:
            k = ts['id']
            # Base Departure Capacity check
            if not routes[k] and base_load[ts['b_id']] >= base_caps[abs(ts['b_id'])-1]:
                continue
            
            # Spatio-Temporal connectivity
            travel_key = f"{ts['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = ts['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path feasibility
            dest_node = num_tasks + abs(ts['b_id'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_t = time_matrix[return_key]
            if start_time + task_durations[t_idx] + return_t > horizon: continue
            
            # Fuel check
            fuel_cons = (time_matrix[travel_key] * tug_betas[k] * ts['hp']) + \
                        (task_durations[t_idx] * tug_alphas[k] * ts['hp']) + \
                        (return_t * tug_betas[k] * ts['hp'])
            
            if fuel_cons > ts['rem_fuel']: continue
            
            feasible_tugs.append({
                'id': k, 'arr': arr_time, 'hp': ts['hp'],
                'travel_t': time_matrix[travel_key],
                'fuel_leg': fuel_cons - (return_t * tug_betas[k] * ts['hp'])
            })
            
        if not feasible_tugs: continue
        
        # Build optimized coalition using a composite efficiency metric
        # Metric: Travel time + (normalized fuel cost per HP)
        feasible_tugs.sort(key=lambda x: (x['travel_t'] + (x['fuel_leg'] / (x['hp'] + 1))))
        
        selected_ids = []
        current_hp = 0.0
        max_arr = 0.0
        total_travel = 0.0
        base_impact = 0.0
        
        for ft in feasible_tugs:
            if len(selected_ids) >= task_max_vessels[t_idx]: break
            selected_ids.append(ft['id'])
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            total_travel += ft['travel_t']
            if not routes[ft['id']]:
                b_idx = abs(tug_bases[ft['id']]) - 1
                base_impact += (base_load[tug_bases[ft['id']]] + 1) / base_caps[b_idx]
            
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # 5. Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # A. Resource Scarcity (RSI-based)
        rsi = sum(t['hp'] for t in feasible_tugs) / (task_hp_req[t_idx] + 0.1)
        scarcity_score = 15.0 / (rsi + 0.5)
        
        # B. Temporal Tightness
        slack = task_tw_upper[t_idx] - sync_start
        temporal_score = 10.0 * (1.0 - (slack / horizon))
        
        # C. Resource Efficiency (HP delivered per unit of travel time)
        efficiency_score = 5.0 * (current_hp / (total_travel + 0.5))
        
        # D. Multi-Base Balancing
        balancing_penalty = 4.0 * base_impact
        
        total_score = scarcity_score + temporal_score + efficiency_score - balancing_penalty
        
        candidates.append({
            'op': AppendTaskOperator(tugboat_ids=selected_ids, task_id=tid, start_time=sync_start),
            'score': total_score
        })

    if not candidates:
        return None, {}

    # Return the best candidate based on global synchronization score
    best_candidate = max(candidates, key=lambda x: x['score'])
    return best_candidate['op'], {}