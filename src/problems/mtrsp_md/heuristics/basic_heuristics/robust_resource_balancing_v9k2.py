from src.problems.mtrsp_md.components import *
import math

def robust_resource_balancing_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Balancing (RRB) Heuristic.
    
    Fixes feasibility issues by implementing a full-route simulation for every 
    candidate assignment, ensuring Time, Fuel, and Base Capacity constraints 
    are strictly satisfied.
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
    tug_bases = problem_state['tugboat_base_assignment'] # e.g., [-1, -1, -2]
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

    # 3. Pre-calculate Base Usage
    # Base IDs are -1, -2, ...
    base_usage = {}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        if routes[k]:
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    def check_tugboat_feasibility(k_id, target_task_id):
        """Strictly validates if tugboat k can add target_task_id to its route."""
        b_id = tug_bases[k_id]
        b_idx = abs(b_id) - 1
        
        # Base Capacity Check (C7/C8): Only if this is the first task for the tugboat
        if not routes[k_id]:
            if base_usage.get(b_id, 0) >= base_caps[b_idx]:
                return False, None, None, None

        # Simulate the entire route including the new task
        temp_route = routes[k_id] + [target_task_id]
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(b_id)
        
        for tid in temp_route:
            t_idx = tid - 1
            # Travel to task
            travel_key = f"{curr_node}_{tid}"
            if travel_key not in time_matrix: return False, None, None, None
            
            travel_t = time_matrix[travel_key]
            arr_time = curr_time + travel_t
            
            # Start time (C10/C12/C13)
            # If task already has a start time (collaborative), we must arrive by then
            if tid in task_start_times:
                s_time = task_start_times[tid]
                if arr_time > s_time + 1e-6: return False, None, None, None
            else:
                s_time = max(arr_time, task_tw_lower[t_idx])
            
            if s_time > task_tw_upper[t_idx] + 1e-6: return False, None, None, None
            
            # Fuel (C14)
            curr_fuel += travel_t * tug_betas[k_id] * tug_hp[k_id]
            curr_fuel += task_durations[t_idx] * tug_alphas[k_id] * tug_hp[k_id]
            
            curr_time = s_time + task_durations[t_idx]
            curr_node = str(tid)

        # Return to base (C4/C9)
        dest_node = num_tasks + abs(b_id)
        ret_key = f"{curr_node}_{dest_node}"
        if ret_key not in time_matrix: return False, None, None, None
        
        ret_t = time_matrix[ret_key]
        curr_fuel += ret_t * tug_betas[k_id] * tug_hp[k_id]
        
        if curr_time + ret_t > horizon + 1e-6: return False, None, None, None
        if curr_fuel > tug_fuel_cap[k_id] + 1e-6: return False, None, None, None
        
        # Calculate the Earliest Arrival for the target task specifically
        # (This is needed for synchronizing collaborative tugboats)
        prev_node = str(routes[k_id][-1]) if routes[k_id] else str(b_id)
        target_arr = (task_start_times[routes[k_id][-1]] + task_durations[routes[k_id][-1]-1] if routes[k_id] else 0.0) \
                     + time_matrix[f"{prev_node}_{target_task_id}"]
        
        return True, target_arr, curr_fuel, time_matrix[f"{prev_node}_{target_task_id}"]

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Heuristic search: prioritize tasks by deadline
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    candidates = uncompleted[:20] # Increased search breadth
    
    for tid in candidates:
        t_idx = tid - 1
        potential_tugs = []
        
        for k in range(num_tugboats):
            feasible, arr_time, fuel_used, leg_travel = check_tugboat_feasibility(k, tid)
            if feasible:
                potential_tugs.append({
                    'id': k, 'hp': tug_hp[k], 'arr': arr_time, 
                    'travel': leg_travel, 'is_new': (not routes[k])
                })
        
        if not potential_tugs:
            continue

        # Sort tugboats: prefer those already in use (to save base capacity) 
        # and then by smallest HP that fits (efficiency)
        potential_tugs.sort(key=lambda x: (not x['is_new'], x['hp'], x['travel']))
        
        selected_tugs = []
        sum_hp = 0.0
        max_required_arr = 0.0
        
        for pt in potential_tugs:
            selected_tugs.append(pt)
            sum_hp += pt['hp']
            max_required_arr = max(max_required_arr, pt['arr'])
            if sum_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the group
        if sum_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        sync_start = max(max_required_arr, task_tw_lower[t_idx])
        if sync_start > task_tw_upper[t_idx]:
            continue

        # Scoring Logic
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        matching = task_hp_req[t_idx] / sum_hp # Prefer closer HP match
        
        # Penalty for using a new tugboat if base capacity is tight
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_id = tug_bases[st['id']]
                cap_ratio = base_usage.get(b_id, 0) / base_caps[abs(b_id)-1]
                base_penalty += cap_ratio * 2.0

        score = (5.0 * urgency) + (2.0 * matching) - base_penalty
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}