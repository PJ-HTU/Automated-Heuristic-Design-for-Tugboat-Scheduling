from src.problems.mtrsp_md.components import *
import math

def robust_regret_resource_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatio-Temporal Regret Heuristic.
    Focuses on feasibility by accurately simulating tugboat states and 
    prioritizing tasks with high regret or high urgency.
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

    # 3. Precise State Simulation
    # Calculate current state (node, time, fuel) for each tugboat
    tug_states = []
    base_usage = {} # Track how many tugboats from each base are used
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Base nodes in time_matrix are strings. Base -1 is "-1".
        curr_node = str(home_base)
        curr_time = 0.0
        curr_fuel = 0.0
        
        if routes[k]:
            base_usage[home_base] = base_usage.get(home_base, 0) + 1
            prev_node = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task entrance
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                
                # Service at task
                # Note: task_start_times[tid] is the synchronized start for all tugs on that task
                curr_time = task_start_times[tid] + task_durations[t_idx]
                curr_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                
                # After task, tugboat is at task exit (node tid)
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': home_base, 'hp': tug_hp[k]
        })

    # 4. Filter and Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Pre-calculate simple reachability for regret logic
    task_options = {tid: 0 for tid in uncompleted}
    for tid in uncompleted:
        t_idx = tid - 1
        for tug in tug_states:
            travel_key = f"{tug['node']}_{tid}"
            if travel_key in time_matrix:
                if tug['time'] + time_matrix[travel_key] <= task_tw_upper[t_idx]:
                    task_options[tid] += 1

    # Sort tasks by "difficulty" (fewer options and earlier deadlines)
    candidates = sorted(uncompleted, key=lambda x: (task_options[x], task_tw_upper[x-1]))
    
    for tid in candidates[:10]: # Look at the 10 most critical tasks
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            b_idx = abs(tug['b_id']) - 1 # Index for base_capacity list
            
            # Constraint C7: Base Departure Capacity
            if not routes[k] and base_usage.get(tug['b_id'], 0) >= base_caps[b_idx]:
                continue
            
            # Travel Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            earliest_arr = tug['time'] + travel_time
            
            # Constraint C10: Time Window
            if earliest_arr > task_tw_upper[t_idx]: continue
            
            # Potential start time (will be synchronized across coalition)
            potential_start = max(earliest_arr, task_tw_lower[t_idx])
            
            # Constraint C11: Planning Horizon
            service_end = potential_start + task_durations[t_idx]
            dest_node = num_tasks + abs(tug['b_id']) # n - b where b is negative
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_dist_time = time_matrix[return_key]
            if service_end + return_dist_time > horizon: continue
            
            # Constraint C14: Fuel Capacity (must include return trip)
            fuel_needed = (travel_time * tug_betas[k] * tug_hp[k]) + \
                          (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                          (return_dist_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + fuel_needed > tug_fuel_cap[k]: continue
            
            # If all checks pass, tug is feasible
            # Metric: fuel cost per HP (efficiency)
            efficiency = (travel_time * tug_betas[k] * tug_hp[k]) / tug['hp']
            feasible_tugs_for_task.append({
                'id': k, 'hp': tug['hp'], 'arr': earliest_arr, 'eff': efficiency
            })
            
        if not feasible_tugs_for_task: continue
        
        # Try to form a coalition
        feasible_tugs_for_task.sort(key=lambda x: x['eff'])
        
        selected_tugs = []
        accumulated_hp = 0.0
        max_arrival_time = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft)
            accumulated_hp += ft['hp']
            max_arrival_time = max(max_arrival_time, ft['arr'])
            
            # Check C1 & C2
            if accumulated_hp >= task_hp_req[t_idx]:
                if len(selected_tugs) <= task_max_vessels[t_idx]:
                    break
        
        # Validate Coalition Feasibility
        if accumulated_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Final calculations for the operator
        final_start_time = max(max_arrival_time, task_tw_lower[t_idx])
        
        # Heuristic Scoring
        # 1. Regret: How much worse is the next available tug if we don't use the best?
        regret = 0.0
        if len(feasible_tugs_for_task) > len(selected_tugs):
            regret = feasible_tugs_for_task[len(selected_tugs)]['eff'] - selected_tugs[-1]['eff']
            
        # 2. Urgency: How close are we to the deadline?
        urgency = 1.0 / (task_tw_upper[t_idx] - final_start_time + 0.1)
        
        # 3. Resource scarcity: Tasks with fewer options get priority
        scarcity = 1.0 / (task_options[tid] + 1)
        
        score = (scarcity * 50.0) + (regret * 10.0) + (urgency * 5.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=final_start_time
            )

    return best_op, {}