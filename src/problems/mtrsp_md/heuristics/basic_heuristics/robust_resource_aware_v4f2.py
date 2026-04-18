from src.problems.mtrsp_md.components import *
import math

def robust_resource_aware_v4f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Aware Heuristic (RRA) - Fixed for Feasibility.
    Ensures feasibility by performing full-route simulation (time and fuel) 
    including the return-to-base leg for every candidate assignment.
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

    # 3. Calculate Current Base Usage (Only count tugboats that have a route)
    # Base IDs are -1, -2, ...
    base_usage = {}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        if b_id not in base_usage: base_usage[b_id] = 0
        if len(routes[k]) > 0:
            base_usage[b_id] += 1

    # 4. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by deadline urgency
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_tw_lower[x-1]))
    
    # Limit search breadth for efficiency
    search_limit = min(len(uncompleted), 25)
    
    for tid in uncompleted[:search_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            b_idx = abs(b_id) - 1
            
            # Constraint: Base Capacity (Only if starting a new route)
            if len(routes[k]) == 0:
                if base_usage.get(b_id, 0) >= base_caps[b_idx]:
                    continue
            
            # --- Full Route Simulation for Feasibility ---
            temp_route = routes[k] + [tid]
            curr_node = str(b_id)
            curr_time = 0.0
            total_fuel = 0.0
            possible = True
            
            for r_tid in temp_route:
                # Travel to task
                travel_key = f"{curr_node}_{r_tid}"
                if travel_key not in time_matrix:
                    possible = False; break
                
                arr_time = curr_time + time_matrix[travel_key]
                # Start time must respect TW and previous task finish
                s_time = max(arr_time, task_tw_lower[r_tid-1])
                
                # Check TW violation
                if s_time > task_tw_upper[r_tid-1]:
                    possible = False; break
                
                # Fuel: Travel + Service
                total_fuel += time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
                total_fuel += task_durations[r_tid-1] * tug_alphas[k] * tug_hp[k]
                
                curr_node = str(r_tid)
                curr_time = s_time + task_durations[r_tid-1]

            if not possible: continue

            # Return to Base Check
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{curr_node}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            total_fuel += time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            final_time = curr_time + time_matrix[ret_key]
            
            # Constraint: Planning Horizon and Fuel Capacity
            if final_time > horizon or total_fuel > tug_fuel_cap[k]:
                continue
            
            # Arrival time at the SPECIFIC task we are evaluating
            # We need the start time of 'tid' specifically
            travel_to_tid = time_matrix[f"{str(routes[k][-1]) if routes[k] else str(b_id)}_{tid}"]
            start_at_prev = task_start_times[routes[k][-1]] + task_durations[routes[k][-1]-1] if routes[k] else 0.0
            tid_arr = max(start_at_prev + travel_to_tid, task_tw_lower[t_idx])

            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': tid_arr, 
                'fuel_inc': total_fuel, # Total route fuel
                'is_new': len(routes[k]) == 0
            })

        if not feasible_tugs: continue

        # Select tugboats (Greedy by earliest arrival and HP efficiency)
        feasible_tugs.sort(key=lambda x: (x['arr'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] or len(selected_tugs) >= task_max_vessels[t_idx]:
                break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring (Urgency + Efficiency)
        sync_start = max(max_arr, task_tw_lower[t_idx])
        urgency = (horizon - sync_start) / horizon
        hp_efficiency = task_hp_req[t_idx] / (current_hp + 1e-6)
        
        # Base load balancing penalty
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                usage = base_usage.get(tug_bases[st['id']], 0)
                cap = base_caps[abs(tug_bases[st['id']])-1]
                base_penalty += (usage / cap)

        score = (urgency * 20.0) + (hp_efficiency * 10.0) - base_penalty
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}