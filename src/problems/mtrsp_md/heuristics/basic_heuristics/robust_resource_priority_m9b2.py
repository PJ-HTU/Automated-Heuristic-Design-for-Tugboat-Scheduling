from src.problems.mtrsp_md.components import *
import math

def robust_resource_priority_m9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Priority Heuristic (RRP).
    
    Fixes feasibility issues by implementing strict itinerary simulation for fuel,
    time, and base capacity constraints before any task assignment.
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

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Precisely Calculate Tugboat States
    # We must calculate current fuel and time by simulating the existing route
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(1, num_bases + 1)}
    
    for k in range(num_tugboats):
        b_val = tug_bases[k] # e.g., -1, -2
        b_idx = abs(b_val)
        home_node = str(b_val)
        
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = home_node
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev_node = home_node
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += t_travel * tug_betas[k] * tug_hp[k]
                
                # Start task (use the actual start time from solution for accuracy)
                actual_start = task_start_times.get(tid, curr_time + t_travel)
                curr_time = actual_start + task_durations[tid-1]
                
                # Service fuel
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_idx': b_idx, 'b_val': b_val, 'hp': tug_hp[k]
        })

    # 4. Candidate Evaluation with Strict Feasibility Checks
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (earliest deadline)
    candidates = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            
            # C7/C8: Base Capacity Check (only if tugboat is starting its first task)
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']-1]:
                continue
            
            # C12/C13: Time Propagation Check
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            arrival_time = tug['time'] + t_travel
            possible_start = max(arrival_time, task_tw_lower[t_idx])
            
            # C10: Time Window Check
            if possible_start > task_tw_upper[t_idx]: continue
            
            # C11: Planning Horizon & Return to Base Check
            # Node encoding: Base -b has destination node n + b
            dest_node = str(num_tasks + tug['b_idx'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            t_return = time_matrix[return_key]
            finish_time = possible_start + task_durations[t_idx]
            if finish_time + t_return > horizon: continue
            
            # C14: Fuel Capacity Check (Total itinerary: current + new task + return)
            added_fuel = (t_travel * tug_betas[k] * tug_hp[k]) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                         (t_return * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + added_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arrival': arrival_time, 'extra_fuel': added_fuel
            })

        # C1/C2: Collaborative Requirements
        if not feasible_tugs: continue
        
        # Sort tugboats to use the smallest sufficient set (prioritize early arrival)
        feasible_tugs.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        total_hp = 0.0
        max_arrival = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            total_hp += ft['hp']
            max_arrival = max(max_arrival, ft['arrival'])
            
            # Stop if we meet HP requirement and respect max tugs
            if total_hp >= task_hp_req[t_idx]:
                if len(selected_tugs) <= task_max_vessels[t_idx]:
                    break
        
        # Final validation of the group
        if total_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
            sync_start = max(max_arrival, task_tw_lower[t_idx])
            
            # Scoring: Prioritize tasks with fewer options and earlier deadlines
            options_count = len(feasible_tugs)
            urgency = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
            score = (100.0 / (options_count + 1)) + (50.0 * urgency)
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=[t['id'] for t in selected_tugs],
                    task_id=tid,
                    start_time=sync_start
                )
        
        # Optimization: If we found a very urgent task we can satisfy, return it
        if best_op and max_score > 120: 
            break

    return best_op, {}