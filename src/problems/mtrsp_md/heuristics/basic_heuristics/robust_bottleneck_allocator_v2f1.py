from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_allocator_v2f1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Allocator (RBA).
    Fixes feasibility by strictly validating the complete path (Home -> ... -> New Task -> Home)
    and ensuring synchronized start times for collaborative tasks.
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

    # 3. Pre-calculate Tugboat States and Base Usage
    tug_states = []
    # Base indices are -1, -2, ...
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, home_base
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = home_base
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Timing is driven by the solution's start times
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = tid
            c_node = prev
        
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k]
        })

    # 4. Candidate Task Evaluation
    # Priority: Earlier deadlines and higher horsepower requirements
    uncompleted.sort(key=lambda t: (task_tw_upper[t-1], -task_hp_req[t-1]))
    
    best_op = None
    max_score = -float('inf')
    
    # Limit search breadth for efficiency
    search_limit = min(len(uncompleted), 20)
    
    for tid in uncompleted[:search_limit]:
        t_idx = tid - 1
        potential_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # Constraint (C7/C8): Base Capacity (only if tugboat is starting its first task)
            if not routes[k]:
                if base_usage[b_id] >= base_caps[abs(b_id)-1]:
                    continue
            
            # Constraint (C12/C13): Travel Time Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest this specific tugboat can start
            tug_earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            if tug_earliest_start > task_tw_upper[t_idx]:
                continue
            
            # Constraint (C4/C9/C14): Return-to-Base and Fuel Feasibility
            # We must verify that AFTER this task, the tugboat can still return home
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_travel_time = time_matrix[ret_key]
            service_finish = tug_earliest_start + task_durations[t_idx]
            
            if service_finish + ret_travel_time > horizon:
                continue
            
            # Fuel check: current + travel_to + service + travel_back
            f_to = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_back = ret_travel_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_to + f_service + f_back > tug_fuel_cap[k]:
                continue
            
            potential_tugs.append({
                'id': k, 'hp': tug['hp'], 'earliest_start': tug_earliest_start,
                'travel_dist': time_matrix[travel_key],
                'fuel_impact': f_to + f_service
            })

        # Check if task requirements can be met (C1, C2)
        if not potential_tugs: continue
        
        # Sort tugs by earliest start time and then fuel impact
        potential_tugs.sort(key=lambda x: (x['earliest_start'], x['fuel_impact']))
        
        selected_tugs = []
        current_hp = 0.0
        required_hp = task_hp_req[t_idx]
        max_vessels = task_max_vessels[t_idx]
        
        actual_start_time = 0.0
        
        for pt in potential_tugs:
            selected_tugs.append(pt)
            current_hp += pt['hp']
            actual_start_time = max(actual_start_time, pt['earliest_start'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # Final Feasibility Validation for the group
        if current_hp < required_hp or actual_start_time > task_tw_upper[t_idx]:
            continue

        # Double check fuel for the synchronized start time (if it shifted forward)
        # (Though shifting start time forward doesn't increase fuel, only time)
        
        # Scoring: Blend of urgency, efficiency, and resource preservation
        # Lower idle time and lower fuel consumption is better
        avg_travel = sum(st['travel_dist'] for st in selected_tugs) / len(selected_tugs)
        urgency = (horizon - task_tw_upper[t_idx]) / horizon
        
        # Resource Scarcity: How many other tugs could have done this?
        scarcity = 1.0 / (len(potential_tugs) + 0.1)
        
        score = (urgency * 5.0) + (scarcity * 3.0) - (avg_travel * 0.5)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[st['id'] for st in selected_tugs],
                task_id=tid,
                start_time=actual_start_time
            )

    return best_op, {}