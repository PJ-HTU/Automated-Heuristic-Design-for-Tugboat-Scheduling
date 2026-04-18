import random
from typing import List, Dict, Union, Tuple

def robust_slack_priority_v2_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    HEURISTIC STRATEGY:
    A robust greedy approach that prioritizes tasks by slack while strictly enforcing 
    fuel, base capacity, and return-to-origin constraints to ensure feasibility.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    routes = solution.routes
    task_start_times = solution.task_start_times
    task_tugboats = solution.task_tugboats

    # 2. Track Base Usage (C7/C8)
    # Base IDs are -1, -2, ...
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_capacity) - 1, -1)}
    for k, route in enumerate(routes):
        if len(route) > 0:
            base_usage[tug_base[k]] += 1

    # 3. Calculate current state of each tugboat (Location, Time, Fuel Consumed)
    tugboat_states = []
    for k in range(num_tugboats):
        route = routes[k]
        home_base = tug_base[k]
        
        curr_node = home_base
        curr_time = 0.0
        curr_fuel = 0.0
        
        for t_id in route:
            # Travel to task
            travel_key = f"{curr_node}_{t_id}"
            t_travel = time_matrix.get(travel_key, 0.0)
            curr_fuel += t_travel * tug_beta[k] * tug_hp[k]
            
            # Service
            t_start = task_start_times[t_id]
            duration = task_duration[t_id-1]
            curr_fuel += duration * tug_alpha[k] * tug_hp[k]
            
            curr_node = t_id
            curr_time = t_start + duration
            
        tugboat_states.append({
            'node': curr_node,
            'time': curr_time,
            'fuel': curr_fuel,
            'home_base': home_base
        })

    # 4. Identify uncompleted tasks and sort by urgency (Slack)
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Sort tasks by latest allowable start time (urgency)
    uncompleted_tasks.sort(key=lambda x: tw_upper[x-1])

    # 5. Greedy Search for feasible assignment
    for t_id in uncompleted_tasks:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        feasible_candidates = []
        
        for k in range(num_tugboats):
            state = tugboat_states[k]
            home_base = state['home_base']
            dest_node = num_tasks + abs(home_base) # Formula: n - b where b is negative
            
            # Check Base Capacity if this is the tugboat's first task
            if len(routes[k]) == 0 and base_usage[home_base] >= base_capacity[abs(home_base)-1]:
                continue
                
            # Travel Time to Task
            to_task_key = f"{state['node']}_{t_id}"
            travel_to = time_matrix.get(to_task_key, 999999.0)
            
            arrival_time = state['time'] + travel_to
            earliest_start = max(arrival_time, tw_lower[t_idx])
            
            # Constraint: Time Window (C10)
            if earliest_start > tw_upper[t_idx]:
                continue
            
            # Constraint: Planning Horizon (C11)
            finish_time = earliest_start + task_duration[t_idx]
            if finish_time > planning_horizon:
                continue
                
            # Constraint: Return to Base Feasibility (C4/C14)
            # Must be able to return to home base within time and fuel limits
            back_home_key = f"{t_id}_{dest_node}"
            travel_home = time_matrix.get(back_home_key, 999999.0)
            
            if finish_time + travel_home > planning_horizon:
                continue
                
            # Fuel Calculation
            fuel_to = travel_to * tug_beta[k] * tug_hp[k]
            fuel_service = task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
            fuel_home = travel_home * tug_beta[k] * tug_hp[k]
            
            total_projected_fuel = state['fuel'] + fuel_to + fuel_service + fuel_home
            
            if total_projected_fuel <= tug_fuel_cap[k]:
                feasible_candidates.append({
                    'id': k,
                    'start_time': earliest_start,
                    'hp': tug_hp[k]
                })

        # Sort candidates by earliest arrival to minimize idle time
        feasible_candidates.sort(key=lambda x: x['start_time'])
        
        selected_tugs = []
        accumulated_hp = 0.0
        
        for cand in feasible_candidates:
            selected_tugs.append(cand)
            accumulated_hp += cand['hp']
            
            # Check if requirements met
            if accumulated_hp >= req_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a feasible set!
                    final_tug_ids = [c['id'] for c in selected_tugs]
                    final_start = max(c['start_time'] for c in selected_tugs)
                    
                    return AppendTaskOperator(
                        tugboat_ids=final_tug_ids,
                        task_id=t_id,
                        start_time=final_start
                    ), algorithm_data
                else:
                    # Too many tugboats needed for this task via this greedy selection
                    break 

    return None, algorithm_data