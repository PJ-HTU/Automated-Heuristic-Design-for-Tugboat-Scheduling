from src.problems.mtrsp_md.components import *
import math

def robust_resource_matching_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Matching Heuristic (RRM).
    
    Fixes feasibility issues by implementing rigorous forward-looking fuel and 
    time checks, ensuring every assignment maintains a valid return path to 
    the home base.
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

    # 3. Precise Tugboat State Tracking
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Base destination node is num_tasks + abs(home_base)
        dest_node_idx = num_tasks + abs(home_base)
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                travel_key = f"{prev_node}_{tid}"
                travel_time = time_matrix.get(travel_key, 0.0)
                
                # Fuel: Travel to task + Service
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                
                # Time: Start time + Duration
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0,
            'dest': str(dest_node_idx)
        })

    # 4. Evaluation Loop
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (Earliest start time)
    uncompleted.sort(key=lambda x: (task_tw_lower[x-1], task_tw_upper[x-1]))
    
    for tid in uncompleted[:30]: # Limit search for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            
            # Constraint: Base Capacity
            if not tug['in_use']:
                if base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                    continue
            
            # Constraint: Reachability and Time Window
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_at_task = tug['time'] + travel_time
            actual_start = max(arrival_at_task, task_tw_lower[t_idx])
            
            if actual_start > task_tw_upper[t_idx]: continue
            
            # Constraint: Return Path (Time)
            finish_time = actual_start + task_durations[t_idx]
            return_key = f"{tid}_{tug['dest']}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            if finish_time + return_travel_time > horizon: continue
            
            # Constraint: Fuel Capacity (Must include return trip)
            fuel_to_task = travel_time * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = return_travel_time * tug_betas[k] * tug_hp[k]
            
            total_potential_fuel = tug['fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_potential_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'start': actual_start,
                'travel': travel_time, 'fuel_inc': fuel_to_task + fuel_service
            })

        # Check if collective HP requirement can be met
        if not feasible_tugs: continue
        total_hp = sum(t['hp'] for t in feasible_tugs)
        if total_hp < task_hp_req[t_idx]: continue
        
        # Selection Strategy: Minimize overkill and maximize efficiency
        # Sort by HP (ascending) to preserve large tugs, then by travel time
        feasible_tugs.sort(key=lambda x: (x['hp'], x['travel']))
        
        selected_tugs = []
        acc_hp = 0.0
        latest_start = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            latest_start = max(latest_start, ft['start'])
            if acc_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the group
        if acc_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue

        # Simple but effective scoring: Priority to early tasks and low travel
        urgency_score = (horizon - latest_start) / horizon
        travel_score = 1.0 / (1.0 + sum(t['travel'] for t in selected_tugs))
        hp_efficiency = task_hp_req[t_idx] / acc_hp
        
        score = (urgency_score * 10) + (travel_score * 5) + (hp_efficiency * 2)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=latest_start
            )

    return best_op, {}