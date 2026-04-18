import math
from typing import List, Dict, Union, Tuple

def robust_greedy_synergy_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that prioritizes feasibility by strictly checking 
    base capacity, fuel limits (including return journey), and time windows.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Track Base Capacity (C7/C8)
    # Count how many tugboats from each base are already used
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            base_usage[tug_base[k]] += 1

    # 3. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 4. Calculate Urgency (Time Window Tightness)
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        urgency = 1.0 / (tw_width + 0.5) + 1.0 / (task_tw_lower[idx] + 1.0)
        task_scores.append((urgency, t_id))
    task_scores.sort(key=lambda x: x[0], reverse=True)

    # 5. Helper to calculate current fuel consumption for a tugboat
    def get_current_fuel(k, route):
        if not route: return 0.0
        fuel = 0.0
        b_idx = tug_base[k]
        
        # Base to first task
        prev_node = b_idx
        for node in route:
            # Transit to task
            travel_t = time_matrix.get(f"{prev_node}_{node}", 0.0)
            fuel += travel_t * tug_beta[k] * tug_hp[k]
            # Service at task
            fuel += task_service_time[node-1] * tug_alpha[k] * tug_hp[k]
            prev_node = node
        return fuel

    # 6. Evaluate candidates
    for _, t_id in task_scores:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_v = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            b_idx = tug_base[k]
            dest_node = num_tasks + abs(b_idx)
            
            # Check Base Capacity for new routes
            if not route and base_usage[b_idx] >= base_cap[abs(b_idx)-1]:
                continue
            
            # Determine current position and time
            if not route:
                curr_node = b_idx
                curr_time = 0.0
            else:
                curr_node = route[-1]
                curr_time = current_sol.task_start_times[curr_node] + task_service_time[curr_node-1]
            
            # Time Feasibility
            travel_to_task = time_matrix.get(f"{curr_node}_{t_id}", 1e6)
            arrival_at_task = curr_time + travel_to_task
            start_time = max(arrival_at_task, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]:
                continue
                
            # Fuel Feasibility (Look-ahead to return to base)
            current_fuel = get_current_fuel(k, route)
            fuel_to_task = travel_to_task * tug_beta[k] * tug_hp[k]
            fuel_service = task_service_time[t_idx] * tug_alpha[k] * tug_hp[k]
            # Return leg from task exit
            travel_to_base = time_matrix.get(f"{t_id}_{dest_node}", 1e6)
            fuel_to_base = travel_to_base * tug_beta[k] * tug_hp[k]
            
            total_fuel_projected = current_fuel + fuel_to_task + fuel_service + fuel_to_base
            
            if total_fuel_projected <= tug_fuel_cap[k]:
                candidates.append({
                    'id': k,
                    'start': start_time,
                    'cost': fuel_to_task,
                    'hp': tug_hp[k]
                })
        
        if not candidates:
            continue
            
        # Strategy: Sort by earliest start, then by fuel efficiency
        candidates.sort(key=lambda x: (x['start'], x['cost']))
        
        selected_tugs = []
        current_hp = 0.0
        final_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            final_start_time = max(final_start_time, cand['start'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_v:
                    # Final check: can all selected tugs start at the synchronized time?
                    if final_start_time <= task_tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=t_id,
                            start_time=final_start_time
                        ), algorithm_data
                break
            if len(selected_tugs) >= max_v:
                break

    return None, algorithm_data