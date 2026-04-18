from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_greedy_f2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Greedy (RBG) Heuristic.
    
    Fixes feasibility issues by:
    1. Correctly accounting for base capacity (total tugs assigned vs base limit).
    2. Precise fuel calculation including the mandatory return-to-base leg.
    3. Strict time-window and planning horizon verification with epsilon tolerances.
    4. Ensuring tugboats only return to their specific designated home base destination nodes.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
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

    EPS = 1e-7  # Tolerance for float comparisons

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Track Current Usage and State
    # Base usage is defined by how many tugboats have non-empty routes
    base_usage = {b_idx: 0 for b_idx in range(1, num_bases + 1)}
    tug_current_state = [] # List of (last_node, available_at_time, fuel_consumed)
    
    for k in range(num_tugboats):
        b_val = tug_bases[k] # e.g., -1, -2
        b_idx = abs(b_val)
        route = routes[k]
        
        if not route:
            tug_current_state.append((str(b_val), 0.0, 0.0))
        else:
            base_usage[b_idx] += 1
            curr_node = str(b_val)
            curr_time = 0.0
            curr_fuel = 0.0
            
            for tid in route:
                # Travel to task
                travel_key = f"{curr_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                # Fuel for travel
                curr_fuel += t_travel * tug_betas[k] * tug_hp[k]
                # Start time is stored in solution
                start_t = task_start_times[tid]
                # Fuel for service
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Update time and node
                curr_time = start_t + task_durations[tid-1]
                curr_node = str(tid)
            
            tug_current_state.append((curr_node, curr_time, curr_fuel))

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Prioritize tasks by earliest deadline and horsepower intensity
    candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in candidates[:20]: # Look at top 20 most urgent tasks
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            b_val = tug_bases[k]
            b_idx = abs(b_val)
            
            # Constraint C7: Base Departure Capacity
            # If tug is not in use, check if base can send another one
            if not routes[k] and base_usage[b_idx] >= base_caps[b_idx-1]:
                continue
                
            last_node, ready_time, used_fuel = tug_current_state[k]
            
            # Travel to candidate task
            travel_key = f"{last_node}_{tid}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            arr_time = ready_time + t_travel
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # Constraint C10: Latest Start Time
            if start_time > task_tw_upper[t_idx] + EPS: continue
            
            # Constraint C4/C9: Return to Home Base
            dest_node = num_tasks + b_idx
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            t_return = time_matrix[return_key]
            end_time = start_time + task_durations[t_idx] + t_return
            
            # Constraint C11: Planning Horizon
            if end_time > horizon + EPS: continue
            
            # Constraint C14: Fuel Capacity
            added_fuel = (t_travel * tug_betas[k] * tug_hp[k]) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                         (t_return * tug_betas[k] * tug_hp[k])
            
            if used_fuel + added_fuel > tug_fuel_cap[k] + EPS: continue
            
            feasible_tugs.append({
                'id': k,
                'hp': tug_hp[k],
                'arr': arr_time,
                'cost': t_travel * tug_betas[k] * tug_hp[k]
            })
            
        # Check if task requirements can be met
        if not feasible_tugs: continue
        
        total_hp_avail = sum(ft['hp'] for ft in feasible_tugs)
        if total_hp_avail < task_hp_req[t_idx] - EPS: continue
        
        # Selection Strategy: Minimize HP waste and Travel Cost
        feasible_tugs.sort(key=lambda x: (x['hp'], x['cost']))
        
        selected = []
        current_hp = 0.0
        max_ready = 0.0
        for ft in feasible_tugs:
            selected.append(ft)
            current_hp += ft['hp']
            max_ready = max(max_ready, ft['arr'])
            if current_hp >= task_hp_req[t_idx] - EPS:
                break
            if len(selected) >= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the group
        if current_hp < task_hp_req[t_idx] - EPS or len(selected) > task_max_vessels[t_idx]:
            continue
            
        # Scoring (Urgency + Efficiency)
        final_start = max(max_ready, task_tw_lower[t_idx])
        urgency = 1.0 / (task_tw_upper[t_idx] - final_start + 0.1)
        hp_efficiency = task_hp_req[t_idx] / current_hp
        
        score = (urgency * 100) + (hp_efficiency * 50)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected],
                task_id=tid,
                start_time=final_start
            )

    return best_op, {}