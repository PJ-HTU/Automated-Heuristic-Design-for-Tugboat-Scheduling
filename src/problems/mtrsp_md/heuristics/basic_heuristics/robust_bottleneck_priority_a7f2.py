from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_priority_a7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Priority (RBP).
    Focuses on strict feasibility by simulating full route lifecycles (including return-to-base)
    and prioritizing tasks with high resource scarcity.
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

    # 3. Precise Tugboat State Simulation
    # We must calculate the state AFTER the last task but BEFORE the return to base.
    tug_states = []
    # base_usage counts how many tugboats have departed from their home base
    base_usage = {b_id: 0 for b_id in range(-1, -num_bases - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Initial state: at home base
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                
                # Service task
                start_t = task_start_times[tid]
                duration = task_durations[tid-1]
                curr_fuel += duration * tug_alphas[k] * tug_hp[k]
                
                curr_time = start_t + duration
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    best_op = None
    max_score = -float('inf')
    
    # 4. Global Scarcity Metric (Weighting tasks that few tugboats can handle)
    task_scarcity = {}
    for tid in uncompleted:
        possible_count = sum(1 for k in range(num_tugboats) if tug_hp[k] >= (task_hp_req[tid-1] / task_max_vessels[tid-1]))
        task_scarcity[tid] = 1.0 / (possible_count / num_tugboats + 0.05)

    # 5. Feasibility-First Evaluation
    for tid in uncompleted:
        t_idx = tid - 1
        candidates = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base Capacity Limit
            if not tug['in_use']:
                # Base index is 0-based in base_caps: base -1 is index 0, -2 is index 1
                if base_usage[tug['b_id']] >= base_caps[abs(tug['b_id']) - 1]:
                    continue
            
            # C12/C13: Reachability and Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix:
                continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = tug['time'] + travel_time
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            # C10/C11: Time Window and Planning Horizon
            if start_time > task_tw_upper[t_idx] or start_time + task_durations[t_idx] > horizon:
                continue
            
            # C4/C14: Return to Base and Fuel Capacity
            # Must check if tugboat can return to home base AFTER this task
            dest_node = num_tasks + abs(tug['b_id'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix:
                continue
            
            return_travel_time = time_matrix[return_key]
            
            # Fuel calculation: Current + Travel to Task + Service + Return to Base
            fuel_to_task = travel_time * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = return_travel_time * tug_betas[k] * tug_hp[k]
            
            total_fuel_projected = tug['fuel'] + fuel_to_task + fuel_service + fuel_return
            
            if total_fuel_projected > tug_fuel_cap[k] or start_time + task_durations[t_idx] + return_travel_time > horizon:
                continue
                
            candidates.append({
                'id': k, 'hp': tug_hp[k], 'arrival': arrival_time, 
                'idle': start_time - tug['time'], 'travel': travel_time
            })

        if not candidates:
            continue

        # Coalition Building (C1/C2)
        # Sort by efficiency: minimize idle time and HP wastage
        candidates.sort(key=lambda x: (x['idle'], x['hp']))
        
        selected_tugs = []
        total_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand)
            total_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if total_hp >= task_hp_req[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        # Final check on HP and Vessel count requirements
        if total_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # 6. Scoring Logic
        actual_start = max(latest_arrival, task_tw_lower[t_idx])
        
        # Priority components
        urgency = 1.0 - (task_tw_upper[t_idx] - actual_start) / horizon
        scarcity = task_scarcity[tid]
        efficiency = 1.0 - (sum(c['idle'] for c in selected_tugs) / (len(selected_tugs) * horizon + 1e-6))
        
        score = (urgency * 15.0) + (scarcity * 10.0) + (efficiency * 5.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[c['id'] for c in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}