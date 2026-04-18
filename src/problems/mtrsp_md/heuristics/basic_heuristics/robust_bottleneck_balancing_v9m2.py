from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_balancing_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck-Urgency Balancing (RBUB).
    
    Fixes feasibility by:
    1. Correctly calculating cumulative fuel/time including the mandatory return-to-base leg.
    2. Strictly enforcing base capacity (total unique tugboats dispatched).
    3. Ensuring all collaborative tugboats can synchronize start times within the window.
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

    # 3. Calculate Current Real-Time State of Tugboats
    # We must know exactly where each tug is, its fuel consumed, and its current time
    tug_states = []
    base_usage = {} # Tracks how many unique tugboats have left each base
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        if home_base not in base_usage: base_usage[home_base] = 0
        
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = home_base
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = home_base
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                
                # Service
                start_t = task_start_times[tid]
                duration = task_durations[tid-1]
                curr_fuel += duration * tug_alphas[k] * tug_hp[k]
                curr_time = start_t + duration
                prev_node = tid
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Filter and Score Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (deadline)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # Base Capacity check
            if not tug['in_use']:
                # If tugboat hasn't started yet, check if base can dispatch more
                if base_usage.get(b_id, 0) >= base_caps[abs(b_id)-1]:
                    continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_at_task = tug['time'] + travel_time
            
            # Earliest start restricted by arrival and window
            earliest_start = max(arrival_at_task, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx] + 1e-6: continue
            
            # Return Path Feasibility (Crucial for Origin Return)
            # Destination node mapping: n - b
            dest_node = num_tasks + abs(b_id)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            finish_time = earliest_start + task_durations[t_idx]
            
            if finish_time + return_travel_time > horizon + 1e-6: continue
            
            # Fuel Check
            f_to_task = travel_time * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_return = return_travel_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_to_task + f_service + f_return > tug_fuel_cap[k] + 1e-6:
                continue
                
            feasible_tugs_for_task.append({
                'id': k,
                'hp': tug['hp'],
                'arrival': arrival_at_task,
                'travel_dist': travel_time,
                'idle': earliest_start - tug['time']
            })
            
        if not feasible_tugs_for_task: continue
        
        # Sort tugboats to pick the most "efficient" ones first
        # Priority: least arrival time (to keep start time early) then least travel
        feasible_tugs_for_task.sort(key=lambda x: (x['arrival'], x['travel_dist']))
        
        selected = []
        total_hp = 0.0
        req_hp = task_hp_req[t_idx]
        max_vessels = task_max_vessels[t_idx]
        actual_start = task_tw_lower[t_idx]
        
        for ft in feasible_tugs_for_task:
            selected.append(ft)
            total_hp += ft['hp']
            actual_start = max(actual_start, ft['arrival'])
            
            if total_hp >= req_hp and len(selected) <= max_vessels:
                break
        
        # Final feasibility check for the group
        if total_hp >= req_hp and len(selected) <= max_vessels and actual_start <= task_tw_upper[t_idx]:
            # Simple Scoring: Urgency + Efficiency
            # Lower window upper = Higher urgency
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            # Lower travel = Higher efficiency
            efficiency = 1.0 - (sum(s['travel_dist'] for s in selected) / (len(selected) * horizon))
            
            score = (urgency * 0.7) + (efficiency * 0.3)
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=[s['id'] for s in selected],
                    task_id=tid,
                    start_time=actual_start
                )

    return best_op, {}