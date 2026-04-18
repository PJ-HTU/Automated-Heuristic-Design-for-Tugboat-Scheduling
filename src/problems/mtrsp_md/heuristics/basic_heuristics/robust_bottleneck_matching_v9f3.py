from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_matching_v9f3(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Fixed Robust Bottleneck Matching (RBM) Heuristic.
    
    Fixes feasibility issues by implementing rigorous fuel re-simulation, 
    strict base capacity accounting for collaborative assignments, 
    and planning horizon validation for return trips.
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
    base_caps = problem_state.get('base_capacity', [])
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Base Usage (C7/C8)
    # Map base ID (e.g., -1) to 0-indexed capacity list
    base_usage = {}
    for k in range(num_tugboats):
        if routes[k]:
            b_id = tug_bases[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted by deadline (earliest deadline first)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:15]: # Limit search for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            b_idx = abs(b_id) - 1
            
            # Constraint C7: Base Capacity (if tugboat is starting its first task)
            if not routes[k]:
                if base_usage.get(b_id, 0) >= base_caps[b_idx]:
                    continue
            
            # Determine current position and time
            curr_node = str(b_id)
            curr_time = 0.0
            if routes[k]:
                last_task = routes[k][-1]
                curr_node = str(last_task)
                curr_time = task_start_times[last_task] + task_durations[last_task-1]
            
            # Travel to task
            travel_key = f"{curr_node}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = curr_time + time_matrix[travel_key]
            # Earliest start time for this specific tugboat
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # Constraint C11 & C14: Re-simulate full route for Fuel and Horizon
            # Full route: Base -> Task1 -> ... -> Current -> tid -> Base
            temp_route = routes[k] + [tid]
            total_fuel = 0.0
            sim_time = 0.0
            sim_node = str(b_id)
            possible = True
            
            for r_tid in temp_route:
                # Travel
                t_key = f"{sim_node}_{r_tid}"
                if t_key not in time_matrix: 
                    possible = False; break
                
                t_travel = time_matrix[t_key]
                total_fuel += t_travel * tug_betas[k] * tug_hp[k]
                
                # Service
                r_start = task_start_times.get(r_tid, earliest_start) if r_tid == tid else task_start_times[r_tid]
                sim_time = r_start + task_durations[r_tid-1]
                total_fuel += task_durations[r_tid-1] * tug_alphas[k] * tug_hp[k]
                sim_node = str(r_tid)
            
            if not possible: continue
            
            # Return to base node (n-b)
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{sim_node}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            total_fuel += time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            ret_finish_time = sim_time + time_matrix[ret_key]
            
            # Final Feasibility Checks (C11, C14)
            if total_fuel > tug_fuel_cap[k]: continue
            if ret_finish_time > horizon: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 
                'fuel_usage': total_fuel, 'b_id': b_id
            })

        if not feasible_tugs: continue
        
        # Collaborative logic: Sort by arrival time then HP efficiency
        feasible_tugs.sort(key=lambda x: (x['arr'], -x['hp']))
        
        coalition = []
        current_hp = 0.0
        latest_arr = 0.0
        temp_base_usage = base_usage.copy()
        
        for ft in feasible_tugs:
            # Check Base Capacity for this specific coalition member
            if not routes[ft['id']]:
                if temp_base_usage.get(ft['b_id'], 0) >= base_caps[abs(ft['b_id'])-1]:
                    continue
                temp_base_usage[ft['b_id']] = temp_base_usage.get(ft['b_id'], 0) + 1
            
            coalition.append(ft)
            current_hp += ft['hp']
            latest_arr = max(latest_arr, ft['arr'])
            
            if current_hp >= task_hp_req[t_idx]:
                break
            if len(coalition) >= task_max_vessels[t_idx]:
                break
        
        # Validate Coalition requirements (C1, C2)
        if current_hp < task_hp_req[t_idx]: continue
        
        # Calculate Score
        start_time = max(latest_arr, task_tw_lower[t_idx])
        slack = task_tw_upper[t_idx] - start_time
        urgency = 1.0 / (slack + 0.1)
        
        # Preference for using fewer tugboats and less fuel
        efficiency = 1000.0 / (sum(c['fuel_usage'] for c in coalition) + 1.0)
        
        score = (urgency * 50.0) + efficiency + (len(feasible_tugs) * 2.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[c['id'] for c in coalition],
                task_id=tid,
                start_time=start_time
            )

    return best_op, {}