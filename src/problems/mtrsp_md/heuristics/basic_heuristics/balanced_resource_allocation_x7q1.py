from src.problems.mtrsp_md.components import *
import math

def balanced_resource_allocation_x7q1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource Allocation Heuristic (BRA).
    Focuses on absolute feasibility by simulating the entire route lifecycle 
    (Base -> Tasks -> Base) for every assignment.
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

    # 3. Pre-calculate Base Usage and Current Tugboat States
    # Base indices in problem are -1, -2...
    base_usage = {}
    for b_idx in range(1, problem_state['num_bases'] + 1):
        base_usage[-b_idx] = 0
    
    for k in range(num_tugboats):
        if routes[k]:
            base_usage[tug_bases[k]] += 1

    # 4. Evaluate Candidates
    # Sort by urgency (Earliest Start Time)
    uncompleted.sort(key=lambda x: task_tw_lower[x-1])
    
    best_op = None
    max_score = -float('inf')
    
    # Search limit to maintain efficiency
    search_limit = min(len(uncompleted), 20)
    
    for tid in uncompleted[:search_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            home_base = tug_bases[k]
            dest_node = num_tasks + abs(home_base)
            
            # --- Constraint: Base Capacity ---
            if not routes[k] and base_usage[home_base] >= base_caps[abs(home_base)-1]:
                continue
            
            # --- Constraint: Route Simulation (Time & Fuel) ---
            # We simulate the route including the potential new task 'tid'
            temp_route = routes[k] + [tid]
            
            curr_time = 0.0
            curr_fuel = 0.0
            curr_node = str(home_base)
            possible = True
            
            for r_tid in temp_route:
                # Travel to task
                travel_key = f"{curr_node}_{r_tid}"
                if travel_key not in time_matrix:
                    possible = False; break
                
                arr_time = curr_time + time_matrix[travel_key]
                # Fuel for travel
                curr_fuel += time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
                
                # Start time logic
                s_time = max(arr_time, task_tw_lower[r_tid-1])
                if s_time > task_tw_upper[r_tid-1]:
                    possible = False; break
                
                # Service duration
                curr_fuel += task_durations[r_tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = s_time + task_durations[r_tid-1]
                curr_node = str(r_tid)
            
            if not possible: continue
            
            # Return to base check
            return_key = f"{curr_node}_{dest_node}"
            if return_key not in time_matrix: continue
            
            curr_fuel += time_matrix[return_key] * tug_betas[k] * tug_hp[k]
            curr_time += time_matrix[return_key]
            
            # Final constraints
            if curr_time > horizon or curr_fuel > tug_fuel_cap[k]:
                continue
                
            # If we reached here, tugboat k can feasibly serve tid at the end of its route
            # Calculate arrival time specifically for the target task tid
            prev_node = str(routes[k][-1]) if routes[k] else str(home_base)
            target_arr = (task_start_times[routes[k][-1]] + task_durations[routes[k][-1]-1] if routes[k] else 0.0) + time_matrix[f"{prev_node}_{tid}"]
            
            feasible_tugs.append({
                'id': k,
                'hp': tug_hp[k],
                'arr': target_arr,
                'is_active': 1 if routes[k] else 0
            })

        if not feasible_tugs: continue

        # Check if collective HP meets requirement
        total_hp = sum(t['hp'] for t in feasible_tugs)
        if total_hp < task_hp_req[t_idx]: continue
        
        # Selection Strategy: Prefer active tugboats, then smaller HP to preserve large ones
        feasible_tugs.sort(key=lambda x: (-x['is_active'], x['hp'], x['arr']))
        
        selected_tugs = []
        acc_hp = 0.0
        latest_arr = 0.0
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            latest_arr = max(latest_arr, ft['arr'])
            if acc_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        if acc_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue

        # --- Scoring ---
        final_start = max(latest_arr, task_tw_lower[t_idx])
        slack = task_tw_upper[t_idx] - final_start
        
        # Priority: Urgency (low slack) and maximizing task completion
        score = 1000.0 - (slack * 10.0) + (acc_hp / total_hp * 5.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=final_start
            )

    return best_op, {}