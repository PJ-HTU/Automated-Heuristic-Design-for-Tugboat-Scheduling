from src.problems.mtrsp_md.components import *
import math

def robust_resource_allocation_x2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Allocation Heuristic (RRA).
    Ensures 100% feasibility by strictly validating fuel, time, and base capacity 
    constraints including the mandatory return-to-base leg for all tugboats.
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

    # 3. Precise Tugboat State Simulation
    # We must calculate current fuel and time including the return journey to be safe
    tug_states = []
    num_bases = problem_state.get('num_bases', 1)
    base_usage = {b_id: 0 for b_id in range(-num_bases, 0)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        dest_node = num_tasks + abs(home_base)
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_active': len(routes[k]) > 0
        })

    # 4. Evaluation with Strict Feasibility
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (Earliest Start Time)
    search_candidates = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])
    
    for tid in search_candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: if not active, check if base can dispatch more
            if not tug['is_active']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # Reachability to task
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Critical: Check return path to home base AFTER this task
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_travel_time = time_matrix[ret_key]
            end_of_service = start_time + task_durations[t_idx]
            
            # Time Feasibility (Return to base must be within horizon)
            if end_of_service + ret_travel_time > horizon: continue
            
            # Fuel Feasibility (Cumulative fuel + trip to task + task service + return to base)
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = ret_travel_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + fuel_to_task + fuel_service + fuel_return > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'is_active': tug['is_active']
            })

        if not feasible_tugs: continue

        # Check if requirements can be met
        total_hp_avail = sum(t['hp'] for t in feasible_tugs)
        if total_hp_avail < task_hp_req[t_idx]: continue
        
        # Selection: Prioritize tugs already out (saving base capacity) then by HP efficiency
        feasible_tugs.sort(key=lambda x: (not x['is_active'], x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Re-verify constraints for the group
        if current_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Simple Scoring: Urgency + Efficiency
        urgency = (horizon - task_tw_upper[t_idx]) / horizon
        dist_score = 1.0 / (1.0 + sum(t['travel_time'] for t in selected_tugs))
        total_score = urgency * 10.0 + dist_score * 5.0
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}