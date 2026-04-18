import math

def robust_savings_clustering_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Savings-based Clustering for MTRSP-MB.
    Fixes feasibility issues by implementing strict Look-Ahead checks for:
    1. Fuel capacity (including return to base).
    2. Planning horizon (return to base before T_max).
    3. Collaborative synchronization (all tugs arriving by start_time).
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_max = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # Helper: Calculate fuel consumed by a tugboat for a specific segment
    def get_fuel(tug_id, dist_time, is_service, task_id=None):
        hp = tug_hp[tug_id]
        if is_service:
            return tug_alpha[tug_id] * hp * serv_time[task_id-1]
        return tug_beta[tug_id] * hp * dist_time

    # Helper: Check if a tugboat can feasibly add a task to its current route
    def check_feasibility(tug_id, task_id, candidate_start_time):
        home_base = tug_base_map[tug_id]
        dest_node = num_tasks + abs(home_base)
        route = current_sol.routes[tug_id]
        
        # A. Time Window Check
        if candidate_start_time > tw_upper[task_id-1]:
            return False, 0
        
        # B. Return to Base Time Check
        finish_time = candidate_start_time + serv_time[task_id-1]
        return_key = f"{task_id}_{dest_node}"
        if return_key not in time_matrix: return False, 0
        if finish_time + time_matrix[return_key] > planning_horizon:
            return False, 0
            
        # C. Fuel Check
        total_fuel = 0.0
        curr_node = home_base
        # Calculate fuel for existing route
        for r_task in route:
            move_key = f"{curr_node}_{r_task}"
            total_fuel += get_fuel(tug_id, time_matrix[move_key], False) # Travel to
            total_fuel += get_fuel(tug_id, 0, True, r_task) # Service
            curr_node = r_task
        
        # Add fuel for new task and return trip
        to_task_key = f"{curr_node}_{task_id}"
        if to_task_key not in time_matrix: return False, 0
        total_fuel += get_fuel(tug_id, time_matrix[to_task_key], False)
        total_fuel += get_fuel(tug_id, 0, True, task_id)
        total_fuel += get_fuel(tug_id, time_matrix[return_key], False)
        
        if total_fuel > tug_fuel_max[tug_id]:
            return False, 0
            
        return True, total_fuel

    # 3. Base usage tracking (count only tugboats that have started a route)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for tid, r in enumerate(current_sol.routes):
        if r: base_usage[tug_base_map[tid]] += 1

    # 4. Greedy Selection with Robust Feasibility
    # Sort tasks by tightness and importance
    unserved_tasks.sort(key=lambda x: (tw_upper[x-1], -task_min_hp[x-1]))

    for task_id in unserved_tasks:
        needed_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        
        # Find all tugboats that could potentially reach this task
        candidates = []
        for tid in range(num_tugboats):
            home_base = tug_base_map[tid]
            route = current_sol.routes[tid]
            
            # Base capacity check for new routes
            if not route and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
            
            # Calculate earliest arrival
            if not route:
                prev_node = home_base
                ready_time = 0.0
            else:
                prev_node = route[-1]
                ready_time = current_sol.task_start_times[prev_node] + serv_time[prev_node-1]
            
            move_key = f"{prev_node}_{task_id}"
            if move_key in time_matrix:
                arrival = ready_time + time_matrix[move_key]
                earliest_possible = max(arrival, tw_lower[task_id-1])
                if earliest_possible <= tw_upper[task_id-1]:
                    candidates.append((tid, earliest_possible))
        
        if not candidates: continue
        
        # Sort candidates by arrival time to minimize idle time
        candidates.sort(key=lambda x: x[1])
        
        # Try to form a coalition
        selected_tugs = []
        current_hp = 0.0
        final_start_time = 0.0
        
        for tid, arr_time in candidates:
            # The start time of the task must be the arrival of the LATEST tug in the group
            potential_start = max(final_start_time, arr_time)
            
            # Validate feasibility for this tug with the synchronized start time
            is_feasible, _ = check_feasibility(tid, task_id, potential_start)
            
            if is_feasible:
                selected_tugs.append(tid)
                current_hp += tug_hp[tid]
                final_start_time = potential_start
                
                # Check if requirement met
                if current_hp >= needed_hp:
                    # Double check all selected tugs can still make the (possibly delayed) final_start_time
                    # (Necessary because increasing final_start_time might violate tw_upper or fuel)
                    all_valid = True
                    for check_tid in selected_tugs:
                        valid, _ = check_feasibility(check_tid, task_id, final_start_time)
                        if not valid:
                            all_valid = False
                            break
                    
                    if all_valid and len(selected_tugs) <= max_tugs:
                        return AppendTaskOperator(selected_tugs, task_id, final_start_time), algorithm_data
                    else:
                        # Reset and try different combination if sync fails
                        selected_tugs = []
                        current_hp = 0.0
                        final_start_time = 0.0
            
            if len(selected_tugs) >= max_tugs and current_hp < needed_hp:
                break # Cannot satisfy HP with this set

    return None, algorithm_data