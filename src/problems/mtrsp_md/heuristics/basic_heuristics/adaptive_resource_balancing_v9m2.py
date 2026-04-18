from src.problems.mtrsp_md.components import *
import math

def adaptive_resource_balancing_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Resource-Balancing Heuristic (ARB).
    
    Improves upon SAMO by normalizing objective components and using a 
    greedy-regret style evaluation for task-tugboat assignments.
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

    # 3. Pre-calculate Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    candidates = []
    
    # Dynamic search scope based on problem size
    search_limit = max(15, int(num_tasks * 0.2))
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:search_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'slack': horizon - (start_time + task_durations[t_idx] + ret_time),
                'b_id': tug['b_id'], 'new_dep': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Build coalition greedily based on earliest arrival and efficiency
        feasible_tugs.sort(key=lambda x: (x['arr'], x['cost']/x['hp']))
        
        current_hp = 0.0
        selected_tugs = []
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp >= task_hp_req[t_idx]:
            sync_start = max(max(t['arr'] for t in selected_tugs), task_tw_lower[t_idx])
            total_cost = sum(t['cost'] for t in selected_tugs)
            avg_slack = sum(t['slack'] for t in selected_tugs) / len(selected_tugs)
            
            # Resource Scarcity Index (Total HP available for this task / Required)
            total_avail_hp = sum(ft['hp'] for ft in feasible_tugs)
            rsi = total_avail_hp / (task_hp_req[t_idx] + 1e-6)
            
            candidates.append({
                'tid': tid,
                'tugs': [t['id'] for t in selected_tugs],
                'start': sync_start,
                'cost': total_cost,
                'slack': avg_slack,
                'rsi': rsi,
                'urgency': task_tw_upper[t_idx] - sync_start,
                'base_penalty': sum(1 for t in selected_tugs if t['new_dep'] and base_usage[t['b_id']] >= base_caps[abs(t['b_id'])-1] * 0.8)
            })

    if not candidates:
        return None, {}

    # 5. Normalized Scoring
    # Max/Min for normalization to ensure stability across scales
    max_slack = max(c['slack'] for c in candidates) + 1e-6
    max_cost = max(c['cost'] for c in candidates) + 1e-6
    max_urgency = max(c['urgency'] for c in candidates) + 1e-6
    
    best_op = None
    best_score = -float('inf')
    
    for c in candidates:
        # 1. Bottleneck: Prefer low RSI (high criticality)
        s1 = 1.0 / (c['rsi'] + 0.5)
        # 2. Urgency: Prefer low urgency value (closer to deadline)
        s2 = 1.0 - (c['urgency'] / max_urgency)
        # 3. Efficiency: Prefer low cost
        s3 = 1.0 - (c['cost'] / max_cost)
        # 4. Slack: Prefer high remaining slack
        s4 = c['slack'] / max_slack
        
        # Weighted Score (Weights tuned for completion-first priority)
        score = (10.0 * s1) + (8.0 * s2) + (3.0 * s4) + (2.0 * s3) - (5.0 * c['base_penalty'])
        
        if score > best_score:
            best_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=c['tugs'],
                task_id=c['tid'],
                start_time=c['start']
            )

    return best_op, {}