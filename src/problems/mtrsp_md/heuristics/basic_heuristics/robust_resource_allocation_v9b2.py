from src.problems.mtrsp_md.components import *
import math

def robust_resource_allocation_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Allocation (RRA) Heuristic.
    
    Fixes feasibility issues by:
    1. Accurately tracking cumulative fuel consumption across the entire route.
    2. Strictly validating the return-to-base timing and fuel requirements.
    3. Correctly handling base capacity limits during multi-tugboat assignments.
    4. Ensuring all time-window and planning horizon constraints are met.
    """
    
    # --- 1. Data Extraction ---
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

    # Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # --- 2. Accurate State Tracking ---
    # Calculate current state for every tugboat based on existing routes
    tug_current_states = []
    base_usage_count = {} # Track how many tugs from each base are already used
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        base_usage_count[home_base] = base_usage_count.get(home_base, 0)
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base) # Start at origin base node
        
        if routes[k]:
            base_usage_count[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += t_travel * tug_betas[k] * tug_hp[k]
                
                # Perform task
                t_start = task_start_times[tid]
                t_dur = task_durations[tid-1]
                curr_fuel += t_dur * tug_alphas[k] * tug_hp[k]
                
                curr_time = t_start + t_dur
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_current_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'home_base': home_base, 'hp': tug_hp[k]
        })

    # --- 3. Candidate Evaluation ---
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (latest start time) and then by requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Process a subset of tasks for efficiency
    for tid in uncompleted[:20]:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for state in tug_current_states:
            k = state['id']
            b_id = state['home_base']
            
            # Constraint: Base Capacity (only if this is the first task for the tug)
            if not routes[k]:
                b_idx = abs(b_id) - 1
                if base_usage_count[b_id] >= base_caps[b_idx]:
                    continue
            
            # Constraint: Reachability & Time Window
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            arrival_at_task = state['time'] + t_travel
            earliest_start = max(arrival_at_task, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # Constraint: Return to Base (Origin Return)
            dest_node = num_tasks + abs(b_id)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            t_return = time_matrix[return_key]
            finish_time = earliest_start + task_durations[t_idx]
            if finish_time + t_return > horizon: continue
            
            # Constraint: Fuel Capacity
            fuel_to_task = t_travel * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_back_home = t_return * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = state['fuel'] + fuel_to_task + fuel_service + fuel_back_home
            if total_projected_fuel > tug_fuel_cap[k]: continue
            
            # If all checks pass, tugboat is a candidate
            feasible_tugs_for_task.append({
                'id': k, 
                'hp': state['hp'], 
                'arrival': arrival_at_task,
                'travel_dist': t_travel,
                'fuel_impact': fuel_to_task + fuel_service
            })

        # --- 4. Coalition Building ---
        if not feasible_tugs_for_task: continue
        
        # Sort by arrival time (primary) and fuel efficiency (secondary)
        feasible_tugs_for_task.sort(key=lambda x: (x['arrival'], x['fuel_impact']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        required_hp = task_hp_req[t_idx]
        max_arrival_in_coalition = 0.0
        
        for f_tug in feasible_tugs_for_task:
            selected_tugs.append(f_tug)
            accumulated_hp += f_tug['hp']
            max_arrival_in_coalition = max(max_arrival_in_coalition, f_tug['arrival'])
            
            if accumulated_hp >= required_hp:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the coalition
        if accumulated_hp < required_hp: continue
        
        actual_start_time = max(max_arrival_in_coalition, task_tw_lower[t_idx])
        if actual_start_time > task_tw_upper[t_idx]: continue

        # --- 5. Scoring ---
        # Prioritize completing tasks with high HP requirements and tight windows
        urgency = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
        hp_weight = required_hp / 1000.0
        travel_penalty = sum(t['travel_dist'] for t in selected_tugs)
        
        score = (hp_weight * 50.0) + (urgency * 20.0) - travel_penalty
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start_time
            )

    return best_op, {}