from src.problems.mtrsp_md.components import *
import math

def balanced_resource_urgency_a7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource and Urgency Heuristic (BRU).
    
    Improves stability by using normalized scoring metrics and a more robust 
    tugboat selection logic that prioritizes utilization of already active 
    vessels to preserve base capacity.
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

    # 3. Pre-calculate Tugboat States and Base Usage
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'active': len(routes[k]) > 0
        })

    # 4. Adaptive Candidate Selection
    # Sort primarily by deadline, secondarily by HP requirement (harder tasks first)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Evaluate a larger percentage of tasks for better global perspective
    eval_count = max(min(len(uncompleted), 30), int(len(uncompleted) * 0.4))
    candidates = uncompleted[:eval_count]
    
    best_op = None
    max_score = -float('inf')
    
    for tid in candidates:
        t_idx = tid - 1
        potential_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: Only if tugboat hasn't started yet
            if not tug['active'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            potential_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'active': tug['active'],
                'b_id': tug['b_id']
            })

        if not potential_tugs: continue

        # Collaborative Selection Logic: 
        # Prioritize 1) Active tugboats (save base capacity) 2) Low travel time
        potential_tugs.sort(key=lambda x: (not x['active'], x['travel_time']))
        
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
        
        # Final timing
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Components (Normalized 0-1 where possible)
        # 1. Urgency: Remaining window after start
        urgency = 1.0 - ((task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 2. Resource Tightness: Ratio of required HP to available HP in vicinity
        # Helps identify tasks that "must" be done now because few tugs can reach them
        total_avail_hp = sum(t['hp'] for t in potential_tugs)
        tightness = task_hp_req[t_idx] / (total_avail_hp + 1.0)
        
        # 3. Efficiency: Average travel time relative to horizon
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency = 1.0 - (avg_travel / (horizon / 2))
        
        # 4. Base Preservation: Reward using active tugs, penalize new dispatches if base is full
        base_score = 0.0
        for st in selected_tugs:
            if st['active']:
                base_score += 0.5 / task_max_vessels[t_idx]
            else:
                usage_ratio = base_usage[st['b_id']] / base_caps[abs(st['b_id'])-1]
                base_score -= (usage_ratio * 0.5) / task_max_vessels[t_idx]

        # Composite Score with balanced weights
        # Urgency (40%), Tightness (30%), Efficiency (20%), Base Preservation (10%)
        total_score = (urgency * 4.0) + (tightness * 3.0) + (efficiency * 2.0) + base_score
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}