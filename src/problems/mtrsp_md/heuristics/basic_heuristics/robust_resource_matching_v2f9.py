from src.problems.mtrsp_md.components import *
import math

def robust_resource_matching_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Matching (RRM) Heuristic.
    
    Fixes feasibility issues by implementing a full-route look-ahead for fuel 
    and time constraints, ensuring every assignment maintains a valid return path 
    to the specific home base.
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

    # 3. Pre-calculate Base Usage (C7/C8 Constraints)
    # A tugboat consumes base capacity if its route is not empty.
    base_usage = {} 
    for k in range(num_tugboats):
        b_id = tug_bases[k] # e.g., -1, -2
        if len(routes[k]) > 0:
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 4. Filter and Sort Candidates
    # Sort by urgency (upper bound) and then by resource demand
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    best_op = None
    max_score = -float('inf')
    
    # Limit search breadth for efficiency
    search_limit = min(len(uncompleted), max(10, int(num_tasks * 0.1)))
    
    for tid in uncompleted[:search_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            b_idx = abs(b_id) - 1
            home_node = str(b_id)
            dest_node = str(num_tasks + abs(b_id))
            
            # Constraint C7/C9: Base Capacity check for new tugboats
            if len(routes[k]) == 0:
                if base_usage.get(b_id, 0) >= base_caps[b_idx]:
                    continue
            
            # Calculate current state of tugboat k
            curr_fuel = 0.0
            curr_time = 0.0
            curr_node = home_node
            
            # Replay existing route to get current position, time, and fuel
            valid_route = True
            for r_tid in routes[k]:
                # Travel to task
                leg_key = f"{curr_node}_{r_tid}"
                if leg_key not in time_matrix: 
                    valid_route = False; break
                
                travel_t = time_matrix[leg_key]
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service
                curr_fuel += task_durations[r_tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[r_tid] + task_durations[r_tid-1]
                curr_node = str(r_tid)
            
            if not valid_route: continue

            # --- Feasibility Check for adding 'tid' ---
            # 1. Reachability
            to_task_key = f"{curr_node}_{tid}"
            if to_task_key not in time_matrix: continue
            
            arr_at_task = curr_time + time_matrix[to_task_key]
            start_time = max(arr_at_task, task_tw_lower[t_idx])
            
            # 2. Time Window (C10)
            if start_time > task_tw_upper[t_idx]: continue
            
            # 3. Return Path (C4/C11)
            back_home_key = f"{tid}_{dest_node}"
            if back_home_key not in time_matrix: continue
            
            finish_time = start_time + task_durations[t_idx]
            return_arrival = finish_time + time_matrix[back_home_key]
            if return_arrival > horizon: continue
            
            # 4. Fuel Capacity (C14) - Full Route Calculation
            # New Fuel = Existing Service/Travel + New Travel + New Service + New Return
            new_leg_fuel = time_matrix[to_task_key] * tug_betas[k] * tug_hp[k]
            new_service_fuel = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            new_return_fuel = time_matrix[back_home_key] * tug_betas[k] * tug_hp[k]
            
            total_fuel_needed = curr_fuel + new_leg_fuel + new_service_fuel + new_return_fuel
            if total_fuel_needed > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_at_task, 
                'travel_time': time_matrix[to_task_key],
                'is_new': len(routes[k]) == 0
            })

        # Collaborative Check (C1/C2)
        if not feasible_tugs: continue
        
        # Sort tugs: prioritize those already active to save base capacity, then by HP
        feasible_tugs.sort(key=lambda x: (x['is_new'], -x['hp']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        latest_arrival = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            accumulated_hp += ft['hp']
            latest_arrival = max(latest_arrival, ft['arr'])
            if accumulated_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Verify if requirements are met
        if accumulated_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Scoring Logic (Efficiency + Urgency)
        actual_start = max(latest_arrival, task_tw_lower[t_idx])
        urgency = 1.0 - (task_tw_upper[t_idx] - actual_start) / horizon
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        
        # Score: Higher is better. Focus on completing tasks with high HP reqs early.
        score = (urgency * 10.0) - (avg_travel * 2.0) + (accumulated_hp / 1000.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=float(actual_start)
            )

    return best_op, {}