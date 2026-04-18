from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_resource_allocation_v2n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Allocation Heuristic (RRAH) - Version v2n9
    
    Fixes feasibility issues by implementing strict look-ahead checks for fuel, 
    time windows, and base capacities (both departure and return).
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

    # 3. Calculate Accurate Tugboat States
    # We must track exactly how much fuel is used and where the tug ends
    tug_states = []
    base_departure_counts = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tugboat_base_assignment[k]
        route = routes[k]
        
        fuel_consumed = 0.0
        current_time = 0.0
        current_node = str(home_base)
        
        if route:
            base_departure_counts[home_base] += 1
            prev_node = str(home_base)
            for t_id in route:
                # Travel to task
                travel_key = f"{prev_node}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                fuel_consumed += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
                
                # Start time is already determined in solution
                start_t = task_start_times[t_id]
                duration = task_service_time[t_id - 1]
                
                # Service fuel
                fuel_consumed += duration * tugboat_alpha[k] * tugboat_horsepower[k]
                current_time = start_t + duration
                prev_node = str(t_id)
            current_node = prev_node
            
        tug_states.append({
            'k': k,
            'node': current_node,
            'time': current_time,
            'fuel_used': fuel_consumed,
            'home_base': home_base,
            'hp': tugboat_horsepower[k],
            'is_at_base': (len(route) == 0)
        })

    # 4. Prioritize Tasks
    # Sort by urgency (earliest deadline) then by resource intensity
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], -task_min_horsepower[t-1]))
    
    best_proposal = None
    max_priority_score = -float('inf')
    
    # 5. Feasibility-First Search
    for task_id in uncompleted_tasks_ids[:15]: # Limit breadth for efficiency
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['k']
            home_base = tug['home_base']
            base_idx = abs(home_base) - 1
            
            # C7: Base Departure Capacity
            if tug['is_at_base'] and base_departure_counts[home_base] >= base_capacity[base_idx]:
                continue
            
            # Connection check
            to_task_key = f"{tug['node']}_{task_id}"
            if to_task_key not in time_matrix: continue
            
            travel_time = time_matrix[to_task_key]
            arrival_time = tug['time'] + travel_time
            earliest_start = max(arrival_time, task_time_window_lower[t_idx])
            
            # C10: Latest Start Time
            if earliest_start > task_time_window_upper[t_idx]: continue
            
            # C11 & C4: Return to Home Base Feasibility
            dest_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            finish_time = earliest_start + task_service_time[t_idx]
            if finish_time + return_travel_time > planning_horizon: continue
            
            # C14: Fuel Capacity (Strict Look-ahead)
            fuel_to_task = travel_time * tugboat_beta[k] * tug['hp']
            fuel_service = task_service_time[t_idx] * tugboat_alpha[k] * tug['hp']
            fuel_return = return_travel_time * tugboat_beta[k] * tug['hp']
            
            total_fuel_needed = tug['fuel_used'] + fuel_to_task + fuel_service + fuel_return
            if total_fuel_needed > tugboat_fuel_capacity[k]: continue
            
            feasible_tugs_for_task.append({
                'k': k,
                'hp': tug['hp'],
                'arrival': arrival_time,
                'cost': fuel_to_task + fuel_service,
                'efficiency': tug['hp'] / (fuel_to_task + fuel_service + 1e-6)
            })
            
        if not feasible_tugs_for_task: continue
        
        # Sort tugs to find the best coalition (prioritize cheaper, but capable tugs)
        feasible_tugs_for_task.sort(key=lambda x: x['cost'])
        
        # Try to form a coalition
        best_coalition = None
        min_coalition_cost = float('inf')
        
        # Check combinations from 1 up to max_tugs
        for r in range(1, min(len(feasible_tugs_for_task), max_tugs) + 1):
            for combo in combinations(feasible_tugs_for_task, r):
                if sum(c['hp'] for c in combo) >= req_hp:
                    actual_start = max(max(c['arrival'] for c in combo), task_time_window_lower[t_idx])
                    if actual_start <= task_time_window_upper[t_idx]:
                        total_cost = sum(c['cost'] for c in combo)
                        if total_cost < min_coalition_cost:
                            min_coalition_cost = total_cost
                            best_coalition = ([c['k'] for c in combo], actual_start)
            if best_coalition: break # Found smallest viable group
            
        if best_coalition:
            # Score: High priority for tasks with soonest deadlines and low costs
            urgency = 1.0 / (task_time_window_upper[t_idx] + 0.1)
            score = (urgency * 1000) - (min_coalition_cost * 0.01)
            
            if score > max_priority_score:
                max_priority_score = score
                best_proposal = AppendTaskOperator(
                    tugboat_ids=best_coalition[0],
                    task_id=task_id,
                    start_time=best_coalition[1]
                )

    return best_proposal, {}