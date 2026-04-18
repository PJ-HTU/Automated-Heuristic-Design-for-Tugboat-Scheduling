from src.problems.mtrsp_md.components import *
import math

def global_resource_aware_priority_k9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Global Resource-Aware Priority (GRAP) Heuristic.
    
    Synthesizes the strengths of bottleneck identification and spatio-temporal regret
    by introducing a Task Competition Index and Tugboat Versatility metrics.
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

    # 3. Calculate Global Statistics for Contextual Scoring
    # Task Competition: How many uncompleted tasks overlap in time?
    overlap_count = {tid: 0 for tid in uncompleted}
    for i in range(len(uncompleted)):
        t1 = uncompleted[i]
        for j in range(i + 1, len(uncompleted)):
            t2 = uncompleted[j]
            # Check if time windows [a_i, b_i + dur_i] and [a_j, b_j + dur_j] overlap
            if max(task_tw_lower[t1-1], task_tw_lower[t2-1]) <= min(task_tw_upper[t1-1] + task_durations[t1-1], task_tw_upper[t2-1] + task_durations[t2-1]):
                overlap_count[t1] += 1
                overlap_count[t2] += 1

    # Tugboat Versatility: Ratio of HP to others (higher HP = more versatile/valuable)
    avg_hp = sum(tug_hp) / num_tugboats
    versatility = [hp / avg_hp for hp in tug_hp]

    # Tugboat Current State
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
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': home_base})

    # 4. Evaluate Potential Assignments
    best_op = None
    max_global_score = -float('inf')

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            tug = tug_states[k]
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability & Return Path
            t_key = f"{tug['node']}_{tid}"
            dest_node = num_tasks + abs(tug['b_id'])
            r_key = f"{tid}_{dest_node}"
            
            if t_key not in time_matrix or r_key not in time_matrix:
                continue
            
            arr_time = tug['time'] + time_matrix[t_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]:
                continue
            
            fuel_trip = (time_matrix[t_key] * tug_betas[k] * tug_hp[k]) + \
                        (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                        (time_matrix[r_key] * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + fuel_trip <= tug_fuel_cap[k] and start_time + task_durations[t_idx] + time_matrix[r_key] <= horizon:
                feasible_tugs.append({
                    'id': k, 
                    'start_ready': start_time, 
                    'travel': time_matrix[t_key],
                    'versatility': versatility[k],
                    'hp': tug_hp[k]
                })

        if not feasible_tugs:
            continue

        # Sort tugboats by a mix of early arrival and "low versatility preservation"
        # We want to use the least versatile (lowest HP) tugboats that can fulfill the task
        feasible_tugs.sort(key=lambda x: (x['start_ready'], x['versatility']))
        
        selected_tugs = []
        current_hp = 0.0
        max_start = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_start = max(max_start, ft['start_ready'])
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        if current_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue

        # 5. GRAP Scoring Logic
        # A: Task Criticality (Urgency + Overlap)
        urgency = 1.0 - (task_tw_upper[t_idx] - max_start) / horizon
        competition = overlap_count[tid] / max(1, len(uncompleted))
        criticality = 8.0 * urgency + 4.0 * competition
        
        # B: Resource Efficiency (Spatio-temporal waste)
        total_travel = sum(t['travel'] for t in selected_tugs)
        efficiency = 3.0 * (1.0 - (total_travel / (len(selected_tugs) * horizon)))
        
        # C: Base & Fleet Preservation
        # Penalize using many tugboats for a small task
        fleet_hit = (len(selected_tugs) / task_max_vessels[t_idx]) * 2.0
        
        # Penalize starting from a nearly exhausted base
        base_penalty = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_id = tug_bases[k_id]
                usage_ratio = base_usage[b_id] / base_caps[abs(b_id)-1]
                base_penalty += 5.0 * (usage_ratio ** 2)

        total_score = criticality + efficiency - fleet_hit - base_penalty
        
        if total_score > max_global_score:
            max_global_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=max_start
            )

    return best_op, {}