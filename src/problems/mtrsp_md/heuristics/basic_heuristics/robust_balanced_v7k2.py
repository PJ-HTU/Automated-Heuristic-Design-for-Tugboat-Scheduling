from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_balanced_v7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Balanced Heuristic (RBH) - Version v7k2
    Focuses on strict feasibility by pre-calculating full route costs including return trips.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Accurate Tugboat States (Feasibility Foundation)
    tug_states = []
    base_usage_counts = {b_id: 0 for b_id in set(tugboat_base_assignment)}
    
    for k in range(num_tugboats):
        home_base = tugboat_base_assignment[k]
        dest_node = num_tasks + abs(home_base)
        
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(home_base)
        
        if routes[k]:
            base_usage_counts[home_base] += 1
            prev_node = str(home_base)
            for t_id in routes[k]:
                # Travel to task
                leg_key = f"{prev_node}_{t_id}"
                travel_t = time_matrix.get(leg_key, 0.0)
                # Fuel is calculated based on travel and service
                curr_fuel += travel_t * tugboat_beta[k] * tugboat_horsepower[k]
                
                # Time is fixed by task_start_times in the current solution
                start_t = task_start_times[t_id]
                duration = task_service_time[t_id - 1]
                curr_fuel += duration * tugboat_alpha[k] * tugboat_horsepower[k]
                
                curr_time = start_t + duration
                prev_node = str(t_id)
            curr_node = prev_node

        tug_states.append({
            'k': k, 
            'node': curr_node, 
            'time': curr_time, 
            'fuel_used': curr_fuel,
            'home_base': home_base,
            'dest_node': dest_node,
            'hp': tugboat_horsepower[k],
            'is_idle': not routes[k]
        })

    # 4. Task Prioritization (Heuristic Strategy)
    # Primary: Earliest deadline, Secondary: Required HP
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], task_min_horsepower[t-1]))
    
    best_op = None
    best_score = -float('inf')
    
    # Adaptive search limit to maintain efficiency
    search_limit = 20
    candidates = uncompleted_tasks_ids[:search_limit]

    for task_id in candidates:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_vessels = task_max_tugs[t_idx]
        t_start_min, t_start_max = task_time_window_lower[t_idx], task_time_window_upper[t_idx]
        duration = task_service_time[t_idx]
        
        feasible_for_task = []
        for tug in tug_states:
            # Check Base Capacity (C7) - only if tug is starting its first task
            if tug['is_idle']:
                b_idx = abs(tug['home_base']) - 1
                if base_usage_counts[tug['home_base']] >= base_capacity[b_idx]:
                    continue
            
            # Travel to Task
            to_task_key = f"{tug['node']}_{task_id}"
            if to_task_key not in time_matrix: continue
            
            travel_to_time = time_matrix[to_task_key]
            arrival_at_task = tug['time'] + travel_to_time
            potential_start = max(arrival_at_task, t_start_min)
            
            # Time Window Check (C10)
            if potential_start > t_start_max: continue
            
            # Return to Base Check (C4, C11)
            back_base_key = f"{task_id}_{tug['dest_node']}"
            if back_base_key not in time_matrix: continue
            
            travel_back_time = time_matrix[back_base_key]
            finish_at_base = potential_start + duration + travel_back_time
            if finish_at_base > planning_horizon: continue
            
            # Fuel Capacity Check (C14)
            fuel_to = travel_to_time * tugboat_beta[tug['k']] * tug['hp']
            fuel_service = duration * tugboat_alpha[tug['k']] * tug['hp']
            fuel_back = travel_back_time * tugboat_beta[tug['k']] * tug['hp']
            
            if (tug['fuel_used'] + fuel_to + fuel_service + fuel_back) > tugboat_fuel_capacity[tug['k']]:
                continue
                
            feasible_for_task.append({
                'k': tug['k'],
                'hp': tug['hp'],
                'arrival': arrival_at_task,
                'cost': fuel_to + fuel_service
            })
            
        if not feasible_for_task: continue
        
        # Sort tugs to find best coalition (Earliest arrival, then cheapest)
        feasible_for_task.sort(key=lambda x: (max(x['arrival'], t_start_min), x['cost']))
        
        # Simple Greedy Coalition Building for the task
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for f_tug in feasible_for_task:
            selected_tugs.append(f_tug['k'])
            current_hp += f_tug['hp']
            max_arrival = max(max_arrival, f_tug['arrival'])
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # Final coalition validation
        if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
            final_start = max(max_arrival, t_start_min)
            
            # Scoring: Priority to completing tasks with early deadlines and low fuel impact
            # urgency ranges from 0 to 1
            urgency = (planning_horizon - t_start_max) / planning_horizon
            # fuel_efficiency: penalty based on how many tugs and fuel used
            fuel_impact = sum(f['cost'] for f in feasible_for_task if f['k'] in selected_tugs)
            
            score = (urgency * 1000) - (fuel_impact * 0.01)
            
            if score > best_score:
                best_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=final_start
                )

    return best_op, {}