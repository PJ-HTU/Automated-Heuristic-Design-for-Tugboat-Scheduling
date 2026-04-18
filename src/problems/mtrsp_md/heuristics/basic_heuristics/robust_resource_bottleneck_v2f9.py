from src.problems.mtrsp_md.components import *
import math

def robust_resource_bottleneck_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Aware Bottleneck (RRAB) Heuristic.
    
    Fixes feasibility issues by:
    1. Tracking cumulative fuel consumption correctly across all previous tasks.
    2. Validating the 'Return to Origin' constraint for the new final task.
    3. Strictly enforcing base capacity (dispatch limits).
    4. Ensuring collaborative tasks meet both count and horsepower requirements.
    """
    
    # 1. Extract Problem Data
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

    # 3. Precise Tugboat State Tracking
    tug_states = []
    # base index in problem is -1, -2... convert to 0-based for base_caps access
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Current status: total fuel consumed, current time, current node
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_time = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                # Service at task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Update time and node (task exit)
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Candidate Tasks
    best_op = None
    max_score = -float('inf')
    
    # Heuristic: Sort by tightness of window and requirement
    candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    
    for tid in candidates[:20]: # Look at top 20 bottlenecks
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity Check (only if tugboat is starting its first task)
            if not tug['in_use']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # C12/C13: Time Propagation
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arr_time = tug['time'] + travel_time
            # C10: Time Window
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # C11: Planning Horizon and C4: Return to Origin Base
            # Base b origin is b (negative), destination node is n + abs(b)
            dest_node = num_tasks + abs(tug['b_id'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            finish_time = start_time + task_durations[t_idx]
            if finish_time + return_travel_time > horizon + 1e-6: continue
            
            # C14: Cumulative Fuel Capacity Check
            # Fuel = (Existing) + (Travel to Task) + (Service) + (Travel back to Base)
            fuel_to_task = travel_time * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = return_travel_time * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = tug['fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_projected_fuel > tug_fuel_cap[k] + 1e-6: continue
            
            feasible_tugs_for_task.append({
                'id': k, 'hp': tug['hp'], 'arrival': arr_time, 
                'travel_dist': travel_time, 'in_use': tug['in_use']
            })

        if not feasible_tugs_for_task: continue

        # 5. Coalition Selection (Greedy for Efficiency)
        # Prioritize 1. Already used tugboats (saves base capacity) 2. Proximity
        feasible_tugs_for_task.sort(key=lambda x: (not x['in_use'], x['travel_dist']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        max_arrival = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft)
            accumulated_hp += ft['hp']
            max_arrival = max(max_arrival, ft['arrival'])
            
            # Stop if we meet HP and Tug count constraints
            if accumulated_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the coalition
        if accumulated_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # 6. Scoring (Maximize score to select the best task to append)
        actual_start = max(max_arrival, task_tw_lower[t_idx])
        # Urgency: tasks ending sooner are prioritized
        urgency = 1.0 / (task_tw_upper[t_idx] - actual_start + 0.1)
        # Efficiency: favor less travel
        avg_travel = sum(t['travel_dist'] for t in selected_tugs) / len(selected_tugs)
        efficiency = 1.0 / (avg_travel + 0.1)
        
        score = (urgency * 100) + (efficiency * 10)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}