from src.problems.mtrsp_md.components import *
import math

def robust_resource_matching_v2k8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Matching (RRM) Heuristic.
    
    Fixes feasibility issues by:
    1. Implementing a rigorous 'Forward Simulation' for fuel and time.
    2. Correctly handling base capacity for multi-tugboat assignments.
    3. Ensuring return-to-base feasibility after every operation.
    4. Using epsilon buffers for floating point stability.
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
    
    EPS = 1e-6

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate current tugboat states accurately
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service
                curr_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'home_base': home_base
        })

    # 4. Prioritize tasks (Deadline first, then HP demand)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    best_op = None
    max_score = -float('inf')
    
    # Limit search breadth for efficiency
    search_limit = max(15, int(num_tasks * 0.2))
    
    for tid in uncompleted[:search_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            is_first_task = not routes[k]
            
            # Constraint: Base Capacity (C7)
            if is_first_task:
                b_idx = abs(tug['home_base']) - 1
                if base_usage[tug['home_base']] >= base_caps[b_idx]:
                    continue
            
            # Constraint: Time Window & Reachability (C12, C13, C10)
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + EPS: continue
            
            # Constraint: Planning Horizon (C11)
            finish_time = start_time + task_durations[t_idx]
            if finish_time > horizon + EPS: continue
            
            # Constraint: Return to Home Base (C4, C9)
            dest_node = num_tasks + abs(tug['home_base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_t = time_matrix[return_key]
            if finish_time + return_travel_t > horizon + EPS: continue
            
            # Constraint: Fuel Capacity (C14)
            fuel_needed = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                          (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                          (return_travel_t * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + fuel_needed > tug_fuel_cap[k] + EPS: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time,
                'is_first': is_first_task, 'travel_t': time_matrix[travel_key]
            })

        # Check if task requirements can be met (C1, C2)
        if not feasible_tugs: continue
        
        # Sort tugs: prioritize those that are already out and have lower HP (save big tugs)
        feasible_tugs.sort(key=lambda x: (x['is_first'], x['hp']))
        
        selected = []
        acc_hp = 0.0
        req_hp = task_hp_req[t_idx]
        max_vessels = task_max_vessels[t_idx]
        
        for ft in feasible_tugs:
            selected.append(ft)
            acc_hp += ft['hp']
            if acc_hp >= req_hp - EPS: break
            if len(selected) >= max_vessels: break
            
        if acc_hp < req_hp - EPS:
            # Try high-HP tugs if small ones failed
            feasible_tugs.sort(key=lambda x: (-x['hp'], x['is_first']))
            selected = []
            acc_hp = 0.0
            for ft in feasible_tugs:
                selected.append(ft)
                acc_hp += ft['hp']
                if acc_hp >= req_hp - EPS: break
                if len(selected) >= max_vessels: break
        
        if acc_hp >= req_hp - EPS and len(selected) <= max_vessels:
            # Calculate synchronized start time
            sync_start = max(task_tw_lower[t_idx], max(s['arr'] for s in selected))
            
            # Scoring Logic
            # 1. Urgency (Tasks near deadline)
            urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
            # 2. HP Efficiency (Don't overkill small tasks with massive tugs)
            hp_efficiency = req_hp / acc_hp if acc_hp > 0 else 1.0
            # 3. Travel Efficiency
            avg_travel = sum(s['travel_t'] for s in selected) / len(selected)
            travel_eff = 1.0 - (avg_travel / horizon)
            
            score = (urgency * 5.0) + (hp_efficiency * 2.0) + (travel_eff * 3.0)
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=[s['id'] for s in selected],
                    task_id=tid,
                    start_time=sync_start
                )

    return best_op, {}