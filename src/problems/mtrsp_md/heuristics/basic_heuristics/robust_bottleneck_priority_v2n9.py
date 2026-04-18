from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_priority_v2n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Priority Heuristic (RBP).
    
    Fixes feasibility by implementing a strict simulation of the entire route 
    (including the return-to-base leg) for every tugboat before assignment.
    Ensures Fuel, Time Window, Base Capacity, and Planning Horizon constraints 
    are met with floating-point safety.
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

    # 3. Pre-calculate Tugboat States (Current State)
    # We must accurately track: Current Node, Current Time, Total Fuel used so far (excluding return leg)
    tug_states = []
    base_usage = {} # How many unique tugboats from each base are used
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        curr_node = str(b_id)
        curr_time = 0.0
        curr_fuel = 0.0
        
        if routes[k]:
            prev = str(b_id)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                t_service = task_durations[tid-1]
                t_start = task_start_times[tid]
                
                curr_fuel += (t_travel * tug_betas[k] * tug_hp[k])
                curr_fuel += (t_service * tug_alphas[k] * tug_hp[k])
                curr_time = t_start + t_service
                prev = str(tid)
            curr_node = prev
            base_usage[b_id] = base_usage.get(b_id, 0) + 1
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'in_use': len(routes[k]) > 0
        })

    best_op = None
    max_score = -float('inf')
    EPS = 1e-6

    # 4. Evaluate Tasks
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for ts in tug_states:
            k = ts['k']
            # Base Capacity Check: Only if tug is not already in the fleet
            if not ts['in_use']:
                if base_usage.get(ts['b_id'], 0) >= base_caps[ts['b_idx']]:
                    continue
            
            # Step A: Travel to Task
            travel_key = f"{ts['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = ts['time'] + time_matrix[travel_key]
            actual_start = max(arr_time, task_tw_lower[t_idx])
            
            # Time Window Check
            if actual_start > task_tw_upper[t_idx] + EPS: continue
            
            # Step B: Return to Base (Feasibility requirement C4/C8/C11)
            dest_node = num_tasks + abs(ts['b_id'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            finish_time = actual_start + task_durations[t_idx]
            total_time_with_return = finish_time + time_matrix[return_key]
            
            if total_time_with_return > horizon + EPS: continue
            
            # Step C: Fuel Calculation (Leg to Task + Service + Leg to Base)
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_to_base = time_matrix[return_key] * tug_betas[k] * tug_hp[k]
            
            total_fuel_needed = ts['fuel'] + fuel_to_task + fuel_service + fuel_to_base
            if total_fuel_needed > tug_fuel_cap[k] + EPS: continue
            
            feasible_tugs.append({
                'k': k,
                'hp': tug_hp[k],
                'arrival': arr_time,
                'travel_dist': time_matrix[travel_key],
                'fuel_inc': fuel_to_task + fuel_service
            })

        if not feasible_tugs: continue

        # 5. Collaborative Selection (Greedy by efficiency)
        # Sort by travel distance primarily to minimize fuel
        feasible_tugs.sort(key=lambda x: (x['travel_dist'], -x['hp']))
        
        selected_k = []
        accumulated_hp = 0.0
        latest_arrival = 0.0
        
        for ft in feasible_tugs:
            selected_k.append(ft['k'])
            accumulated_hp += ft['hp']
            latest_arrival = max(latest_arrival, ft['arrival'])
            
            if accumulated_hp >= task_hp_req[t_idx] - EPS:
                break
            if len(selected_k) >= task_max_vessels[t_idx]:
                break
        
        # Final Requirement Check
        if accumulated_hp < task_hp_req[t_idx] - EPS: continue
        
        # 6. Scoring Logic (Prioritize Bottlenecks and Urgency)
        # Higher score = more attractive
        
        # Metric 1: Urgency (Remaining Window)
        start_time = max(latest_arrival, task_tw_lower[t_idx])
        urgency = 1.0 / (task_tw_upper[t_idx] - start_time + 1.0)
        
        # Metric 2: Resource Scarcity (How many tugs could have done this?)
        scarcity = 1.0 / (len(feasible_tugs) + 1.0)
        
        # Metric 3: Fuel Efficiency
        total_hp_used = sum(tug_hp[k] for k in selected_k)
        hp_waste = total_hp_used - task_hp_req[t_idx]
        
        score = (urgency * 100.0) + (scarcity * 50.0) - (hp_waste * 0.01)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=selected_k,
                task_id=tid,
                start_time=start_time
            )

    return best_op, {}