from src.problems.mtrsp_md.components import *
import math

def robust_resource_utilization_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Utilization (RRU) Heuristic.
    Fixes feasibility issues related to fuel calculation, base capacity, 
    and synchronized start times for collaborative tasks.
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

    # 3. Reconstruct Tugboat States accurately
    # Current node, current time, current fuel consumed
    tug_current_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_t = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Update time and node
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_current_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k]
        })

    # 4. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by Urgency (Early Start + Deadline)
    uncompleted.sort(key=lambda x: (task_tw_lower[x-1], task_tw_upper[x-1]))
    
    # Limit search breadth for efficiency
    search_limit = 20
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_current_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # Constraint: Base departure capacity
            if not routes[k] and base_usage[b_id] >= base_caps[abs(b_id)-1]:
                continue
            
            # Constraint: Reachability (Time Window)
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx] + 1e-7: continue
            
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            finish_time = earliest_start + task_durations[t_idx]
            
            # Constraint: Return to Home Base (Time and Existence)
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if finish_time + ret_time > horizon + 1e-7: continue
            
            # Constraint: Fuel Capacity
            # Total = current + travel_to_task + service + travel_to_base
            fuel_needed = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                          (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                          (ret_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + fuel_needed > tug_fuel_cap[k] + 1e-7: continue
            
            # Calculate metrics for sorting
            # Marginal fuel cost (excluding return which is variable)
            marginal_cost = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                            (task_durations[t_idx] * tug_alphas[k] * tug_hp[k])
            
            feasible_tugs_for_task.append({
                'id': k, 'arr': arr_time, 'cost': marginal_cost, 
                'hp': tug_hp[k], 'b_id': b_id
            })

        if not feasible_tugs_for_task: continue

        # Sort tugs: prioritize those that arrive earlier and have smaller HP (saving big tugs)
        feasible_tugs_for_task.sort(key=lambda x: (x['arr'], x['hp']))
        
        selected_tugs = []
        acc_hp = 0.0
        latest_arr = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            latest_arr = max(latest_arr, ft['arr'])
            
            if acc_hp >= task_hp_req[t_idx] - 1e-7:
                if len(selected_tugs) <= task_max_vessels[t_idx]:
                    # Found a valid coalition
                    actual_start = max(latest_arr, task_tw_lower[t_idx])
                    
                    # Scoring: Combine urgency and fuel efficiency
                    # Higher score is better
                    urgency = (horizon - actual_start) / horizon
                    efficiency = 1.0 / (sum(s['cost'] for s in selected_tugs) + 1.0)
                    hp_waste = 1.0 / (acc_hp - task_hp_req[t_idx] + 1.0)
                    
                    score = (urgency * 10.0) + (efficiency * 5.0) + (hp_waste * 2.0)
                    
                    if score > max_score:
                        max_score = score
                        best_op = AppendTaskOperator(
                            tugboat_ids=[s['id'] for s in selected_tugs],
                            task_id=tid,
                            start_time=actual_start
                        )
                    break
            
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break # Cannot add more tugs to this task

    return best_op, {}