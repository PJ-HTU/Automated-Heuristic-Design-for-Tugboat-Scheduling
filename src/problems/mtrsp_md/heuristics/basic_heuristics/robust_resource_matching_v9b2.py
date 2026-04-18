from src.problems.mtrsp_md.components import *
import math

def robust_resource_matching_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Multi-Base Resource Matching Heuristic.
    Focuses on strict feasibility by validating the entire chain: 
    Base -> Task_1 -> ... -> Task_N -> New_Task -> Base.
    """
    
    # 1. Data Extraction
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

    # 3. Precise State Tracking
    # We must know exactly where each tug is, its current fuel, and if it's already used a base slot.
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                t_idx = tid - 1
                # Transit to task
                transit_key = f"{prev_node}_{tid}"
                transit_time = time_matrix.get(transit_key, 0.0)
                curr_fuel += transit_time * tug_betas[k] * tug_hp[k]
                # Service
                curr_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel_used': curr_fuel, 'b_id': b_id, 'hp': tug_hp[k], 
            'max_f': tug_fuel_cap[k]
        })

    # 4. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (Time Window end) to prioritize difficult tasks
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])

    for tid in uncompleted:
        t_idx = tid - 1
        candidates = []
        
        for tug in tug_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # Constraint: Base Capacity (only if tug is starting its first task)
            if not routes[k] and base_usage[b_id] >= base_caps[abs(b_id)-1]:
                continue
            
            # Constraint: Reachability to Task entrance
            leg_to_task_key = f"{tug['node']}_{tid}"
            if leg_to_task_key not in time_matrix:
                continue
            
            travel_time = time_matrix[leg_to_task_key]
            arrival_at_task = tug['time'] + travel_time
            start_time = max(arrival_at_task, task_tw_lower[t_idx])
            
            # Constraint: Task Time Window
            if start_time > task_tw_upper[t_idx] + 1e-6:
                continue
                
            # Constraint: Return to Base (Post-Service)
            # Must be able to return to home base destination node: num_tasks + abs(b_id)
            dest_node = num_tasks + abs(b_id)
            leg_to_base_key = f"{tid}_{dest_node}"
            if leg_to_base_key not in time_matrix:
                continue
                
            return_travel_time = time_matrix[leg_to_base_key]
            completion_time = start_time + task_durations[t_idx]
            total_time_at_base = completion_time + return_travel_time
            
            if total_time_at_base > horizon + 1e-6:
                continue
                
            # Constraint: Fuel Capacity (Total circuit: Current -> Task -> Base)
            f_to_task = travel_time * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_to_base = return_travel_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel_used'] + f_to_task + f_service + f_to_base > tug['max_f'] + 1e-6:
                continue
            
            candidates.append({
                'id': k, 
                'arrival': arrival_at_task, 
                'fuel_inc': f_to_task + f_service,
                'hp': tug['hp']
            })

        # Check if we can satisfy HP and Tug Count requirements
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival and fuel efficiency
        candidates.sort(key=lambda x: (x['arrival'], x['fuel_inc'] / (x['hp'] + 0.1)))
        
        selected_tugs = []
        total_hp = 0.0
        req_hp = task_hp_req[t_idx]
        max_vessels = task_max_vessels[t_idx]
        actual_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand)
            total_hp += cand['hp']
            actual_start_time = max(actual_start_time, cand['arrival'], task_tw_lower[t_idx])
            if total_hp >= req_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        if total_hp < req_hp:
            continue # Infeasible HP

        # 5. Scoring (Priority)
        # Weight tasks by proximity to deadline and resource scarcity
        urgency = 1.0 / (task_tw_upper[t_idx] - actual_start_time + 0.5)
        scarcity = 1.0 / (len(candidates) + 1)
        hp_efficiency = total_hp / (sum(c['fuel_inc'] for c in selected_tugs) + 1.0)
        
        score = (urgency * 50.0) + (scarcity * 20.0) + (hp_efficiency * 5.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[c['id'] for c in selected_tugs],
                task_id=tid,
                start_time=actual_start_time
            )

    return best_op, {}