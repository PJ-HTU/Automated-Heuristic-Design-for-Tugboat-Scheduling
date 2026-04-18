from src.problems.mtrsp_md.components import *
import math

def spatio_temporal_resource_balancing_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Resource Balancing (STRB) Heuristic.
    
    Synthesizes bottleneck detection with explicit global resource impact 
    and cross-base collaboration logic.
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
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Assess Tugboat and Base States
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'rem_time': horizon - curr_time
        })

    # 4. Evaluate Candidates with Multi-Criteria Scoring
    best_op = None
    max_score = -float('inf')
    
    # Prioritize by a mix of tightness and demand
    eval_list = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in eval_list[:15]: # Look at top 15 most "urgent" tasks
        t_idx = tid - 1
        potential_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Spatial reachability
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return feasibility
            dest_node = num_tasks + abs(tug['b_id'])
            rk = f"{tid}_{dest_node}"
            if rk not in time_matrix: continue
            
            return_time = time_matrix[rk]
            if early_start + task_durations[t_idx] + return_time > horizon: continue
            
            # Fuel check
            fuel_inc = (time_matrix[tk] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (return_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + fuel_inc > tug_fuel_cap[k]: continue
            
            potential_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel': time_matrix[tk], 'b_id': tug['b_id'],
                'impact': (time_matrix[tk] + task_durations[t_idx]) / (tug['rem_time'] + 0.1)
            })

        if not potential_tugs: continue

        # Coalition Building: Try to satisfy HP requirement with minimum impact
        potential_tugs.sort(key=lambda x: (x['impact'], x['travel']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for pt in potential_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(pt)
            current_hp += pt['hp']
            max_arr = max(max_arr, pt['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Resource Scarcity (RSI-like)
        total_avail_hp = sum(t['hp'] for t in potential_tugs)
        scarcity = 1.0 / (total_avail_hp / task_hp_req[t_idx] + 0.5)
        
        # 2. Temporal Urgency
        tightness = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        
        # 3. Global Resource Impact (How much of the fleet's remaining life we use)
        avg_impact = sum(t['impact'] for t in selected_tugs) / len(selected_tugs)
        
        # 4. Base Diversity (Bonus for using tugs from multiple bases to spread load)
        unique_bases = len(set(t['b_id'] for t in selected_tugs))
        base_bonus = 0.5 * (unique_bases - 1)
        
        # 5. Base Saturation Penalty
        sat_penalty = 0.0
        for st in selected_tugs:
            if not routes[st['id']]:
                b_idx = abs(st['b_id']) - 1
                sat_penalty += (base_usage[st['b_id']] / base_caps[b_idx]) ** 2

        # Final Weighted Score
        score = (15.0 * scarcity) + (8.0 * tightness) - (5.0 * avg_impact) + base_bonus - (3.0 * sat_penalty)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}