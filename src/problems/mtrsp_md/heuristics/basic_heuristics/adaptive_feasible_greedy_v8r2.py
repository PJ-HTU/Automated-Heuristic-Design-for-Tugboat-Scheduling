from src.problems.mtrsp_md.components import *
import math

def adaptive_feasible_greedy_v8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Feasible Greedy Heuristic (AFG).
    
    Fixes feasibility by:
    1. Correcting fuel delta calculations (accounting for arc replacement).
    2. Precise base capacity tracking.
    3. Ensuring return-to-base constraints for all involved tugboats.
    4. Using epsilon buffers for temporal constraints.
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
    eps = 1e-5 # For numerical stability
    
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
    # Base indices in problem_state are -1, -2...
    base_usage = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Transit to task
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service fuel
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Time update
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_active': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Heuristic sorting: most difficult/urgent tasks first
    uncompleted.sort(key=lambda x: (task_hp_req[x-1], - (task_tw_upper[x-1] - task_tw_lower[x-1])), reverse=True)
    
    for tid in uncompleted[:20]: # Check top 20 uncompleted tasks
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity check (only for new activations)
            if not tug['is_active']:
                if base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                    continue
            
            # C12/C13: Spatio-temporal checks
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # C10: Latest start time
            if start_time > task_tw_upper[t_idx] + eps: continue
            
            # C4/C11: Return to base check
            # Destination node mapping: n - b (where b is negative)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            finish_time = start_time + task_durations[t_idx]
            total_time_at_base = finish_time + ret_time
            
            if total_time_at_base > horizon + eps: continue
            
            # C14: Fuel check
            # Important: we must add the new travel, new service, and the NEW return trip
            # (The previous return trip is not part of tug['fuel'] because routes[] only contains tasks)
            added_fuel = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                         (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + added_fuel > tug_fuel_cap[k] + eps: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'fuel_cons': added_fuel, 'start': start_time
            })

        if not feasible_tugs: continue

        # Sort by arrival time and horsepower efficiency
        feasible_tugs.sort(key=lambda x: (x['start'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_start = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_start = max(max_start, ft['start'])
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
            
        # Final feasibility check for the coalition
        if current_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Scoring: Priority to completing tasks with minimal fuel and time usage
        # Reward task completion (high weight)
        score = 1000.0 
        # Penalty for late start
        score -= (max_start / horizon) * 50.0
        # Penalty for fuel consumption
        total_f = sum(t['fuel_cons'] for t in selected_tugs)
        score -= (total_f / sum(tug_fuel_cap)) * 100.0
        # Bonus for efficiency (using exactly what's needed)
        score += (task_hp_req[t_idx] / current_hp) * 20.0

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=max_start
            )

    return best_op, {}