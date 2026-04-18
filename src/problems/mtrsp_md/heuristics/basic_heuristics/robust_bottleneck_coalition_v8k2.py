import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_coalition_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic with strict feasibility checks for MTRSP-MB.
    Fixes: Fuel capacity, Base return timing, and Base dispatch limits.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    tug_fuel_max = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # 2. Identify uncompleted tasks and prioritize by bottleneck (Tight TW + High HP)
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted_tasks:
        return None, algorithm_data

    task_priority = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        width = tw_upper[idx] - tw_lower[idx]
        priority = (task_min_hp[idx] * 1.5) / (width + 0.1)
        task_priority.append((priority, t_id))
    task_priority.sort(key=lambda x: x[0], reverse=True)

    # 3. Pre-calculate current state for all tugboats
    tug_states = []
    base_usage = {b: 0 for b in range(-num_bases, 0)}
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        
        # Track base dispatch capacity
        if route:
            base_usage[home_base] += 1
            
        # Calculate current time, location, and fuel spent
        curr_time = 0.0
        curr_loc = home_base
        fuel_spent = 0.0
        
        # Reconstruct route history for precise fuel/time
        prev_node = home_base
        for t_id in route:
            t_idx = t_id - 1
            # Travel to task
            travel_time = time_matrix.get(f"{prev_node}_{t_id}", 0.0)
            curr_time = max(curr_time + travel_time, current_sol.task_start_times[t_id])
            fuel_spent += travel_time * tug_beta[k] * tug_hp[k]
            # Service
            fuel_spent += task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
            curr_time += task_duration[t_idx]
            curr_loc = t_id
            prev_node = t_id
            
        tug_states.append({
            'time': curr_time,
            'loc': curr_loc,
            'fuel': fuel_spent,
            'home_base': home_base
        })

    # 4. Try to assign tasks using a Coalition strategy
    for _, task_id in task_priority:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_v = task_max_tugs[t_idx]
        
        # Find all feasible tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            state = tug_states[k]
            home_base = state['home_base']
            dest_node = num_tasks + abs(home_base)
            
            # Check Base Capacity (C7) - if not already out, check if base can send more
            if not current_sol.routes[k] and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
                
            # Time to arrive at task
            travel_to_task = time_matrix.get(f"{state['loc']}_{task_id}", 999.0)
            arrival = max(state['time'] + travel_to_task, tw_lower[t_idx])
            
            # Feasibility Check A: Task Time Window (C10)
            if arrival > tw_upper[t_idx]:
                continue
            
            # Feasibility Check B: Planning Horizon for service (C11)
            finish_time = arrival + task_duration[t_idx]
            if finish_time > planning_horizon:
                continue
                
            # Feasibility Check C: Return to Base (C4, C12, C13)
            # Must be able to return to home base within planning horizon
            travel_to_base = time_matrix.get(f"{task_id}_{dest_node}", 999.0)
            if finish_time + travel_to_base > planning_horizon:
                continue
                
            # Feasibility Check D: Total Fuel Capacity (C14)
            fuel_to_task = travel_to_task * tug_beta[k] * tug_hp[k]
            fuel_service = task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
            fuel_to_base = travel_to_base * tug_beta[k] * tug_hp[k]
            total_projected_fuel = state['fuel'] + fuel_to_task + fuel_service + fuel_to_base
            
            if total_projected_fuel > tug_fuel_max[k]:
                continue
            
            # If all checks pass, tug is a candidate
            # Score: arrival time + small penalty for using tugboats from far bases
            score = arrival + (travel_to_task * 0.5)
            candidates.append({'id': k, 'arrival': arrival, 'score': score})
            
        # Try to form a coalition from candidates
        if candidates:
            candidates.sort(key=lambda x: x['score'])
            
            selected_tugs = []
            current_hp = 0.0
            latest_arrival = 0.0
            
            for cand in candidates:
                selected_tugs.append(cand['id'])
                current_hp += tug_hp[cand['id']]
                latest_arrival = max(latest_arrival, cand['arrival'])
                
                if current_hp >= req_hp:
                    break
                if len(selected_tugs) >= max_v:
                    break
            
            # Final coalition check
            if current_hp >= req_hp:
                # Re-verify that the latest arrival (the actual start time) doesn't push 
                # anyone over their fuel/time limits for the return trip
                valid_coalition = True
                for k_id in selected_tugs:
                    home_base = tug_states[k_id]['home_base']
                    dest_node = num_tasks + abs(home_base)
                    travel_to_base = time_matrix.get(f"{task_id}_{dest_node}", 999.0)
                    if (latest_arrival + task_duration[t_idx] + travel_to_base) > planning_horizon:
                        valid_coalition = False
                        break
                
                if valid_coalition:
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_arrival
                    ), algorithm_data

    return None, algorithm_data