from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_adaptive_h8z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Adaptive Heuristic (RAH) - Version h8z2
    
    A constructive heuristic designed to reduce performance variability across MTRSP-MB instances
    by using normalized scoring, adaptive search scopes, and robust feasibility checks.
    
    Key Improvements over Basic Heuristics:
    1.  **Normalized Scoring**: Dynamically scales fuel costs relative to instance statistics, 
        ensuring consistent behavior across instances with different fuel/distance scales.
    2.  **Return-Home Awareness**: Explicitly accounts for the "return cost" in the selection 
        logic, preferring tugs that end up closer to their home base (or have cheap return paths).
    3.  **Adaptive Search Scope**: If the most urgent tasks are infeasible (due to constraints), 
        it automatically expands the search to all uncompleted tasks to avoid premature termination.
    4.  **Hierarchical Filtering**: Uses a multi-stage process to filter tugboats and coalitions,
        balancing computational speed with solution quality.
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

    # 3. Calculate Tugboat States & System Stats
    tug_states = []
    base_departure_counts = {i: 0 for i in range(len(base_capacity))}
    
    # Calculate normalization factors
    avg_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1.0
    
    # Estimate average fuel cost for a "standard" task (travel + service)
    # Assume 1 hour travel + avg service time as a baseline for normalization
    avg_service_time = sum(task_service_time) / num_tasks if num_tasks > 0 else 1.0
    avg_fuel_rate_service = (sum(tugboat_alpha) / num_tugboats) * avg_hp if num_tugboats > 0 else 1.0
    avg_fuel_rate_travel = (sum(tugboat_beta) / num_tugboats) * avg_hp if num_tugboats > 0 else 1.0
    
    reference_fuel_cost = (1.0 * avg_fuel_rate_travel) + (avg_service_time * avg_fuel_rate_service)
    if reference_fuel_cost <= 1e-6: reference_fuel_cost = 1.0 # Prevent div/0
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k] # e.g. -1
        base_idx = abs(base_id) - 1
        
        hp = tugboat_horsepower[k]
        alpha = tugboat_alpha[k]
        beta = tugboat_beta[k]
        
        curr_fuel = 0.0
        curr_time = 0.0
        
        if not routes[k]:
            curr_node = str(base_id)
        else:
            base_departure_counts[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                # Travel
                travel_key = f"{prev_node}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0) 
                curr_fuel += t_travel * beta * hp
                
                # Service
                s_start = task_start_times[t_id]
                s_dur = task_service_time[t_id - 1]
                curr_fuel += s_dur * alpha * hp
                curr_time = s_start + s_dur
                prev_node = str(t_id)
            curr_node = prev_node
            
        remaining_fuel = tugboat_fuel_capacity[k] - curr_fuel
        
        tug_states.append({
            'k': k,
            'node': curr_node,
            'time': curr_time,
            'fuel_consumed': curr_fuel,
            'remaining_fuel': remaining_fuel,
            'base_id': base_id,
            'base_idx': base_idx,
            'hp': hp,
            'beta': beta,
            'alpha': alpha,
            'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Sort tasks by Urgency (Latest Start Time)
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    best_proposal = None
    best_score = -float('inf')
    
    # Adaptive Search Strategy
    # Priority 1: Check top 20 urgent tasks
    # Priority 2: If no feasible move found, check the rest
    search_limit = 20
    candidate_pools = []
    
    if len(uncompleted_tasks_ids) <= search_limit:
        candidate_pools.append(uncompleted_tasks_ids)
    else:
        candidate_pools.append(uncompleted_tasks_ids[:search_limit])
        candidate_pools.append(uncompleted_tasks_ids[search_limit:])
    
    for pool in candidate_pools:
        # If we found a valid move in the higher priority pool, don't check lower priority
        # This preserves the "urgency first" strategy while preventing early failure
        if best_proposal is not None:
            break
            
        for task_id in pool:
            t_idx = task_id - 1
            req_hp = task_min_horsepower[t_idx]
            max_tugs = task_max_tugs[t_idx]
            win_start = task_time_window_lower[t_idx]
            win_end = task_time_window_upper[t_idx]
            duration = task_service_time[t_idx]
            
            # 4a. Identify Feasible Tugboats
            feasible_tugs = []
            
            for tug in tug_states:
                k = tug['k']
                
                # Base Capacity Check
                if tug['is_at_base']:
                    if base_departure_counts[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                        continue
                
                # Travel Time
                travel_key = f"{tug['node']}_{task_id}"
                if travel_key not in time_matrix: continue
                travel_time = time_matrix[travel_key]
                
                arrival_at_task = tug['time'] + travel_time
                earliest_start = max(arrival_at_task, win_start)
                
                if earliest_start > win_end: continue
                if earliest_start + duration > planning_horizon: continue
                
                # Return Feasibility Check
                base_dest_node = num_tasks + abs(tug['base_id'])
                return_key = f"{task_id}_{base_dest_node}"
                if return_key not in time_matrix: continue
                return_time = time_matrix[return_key]
                
                if earliest_start + duration + return_time > planning_horizon: continue
                
                # Fuel Calculation
                fuel_to_task = travel_time * tug['beta'] * tug['hp']
                fuel_service = duration * tug['alpha'] * tug['hp']
                fuel_return = return_time * tug['beta'] * tug['hp']
                
                total_trip_cost = fuel_to_task + fuel_service + fuel_return
                
                if total_trip_cost > tug['remaining_fuel']: continue
                
                # Heuristic Metrics
                marginal_cost = fuel_to_task + fuel_service
                
                feasible_tugs.append({
                    'k': k,
                    'hp': tug['hp'],
                    'arrival': arrival_at_task,
                    'marginal_cost': marginal_cost,
                    'return_cost': fuel_return,
                    'total_trip_cost': total_trip_cost
                })
            
            if not feasible_tugs:
                continue
            
            # 4b. Form Coalitions
            # Sort by Marginal Cost + partial weight of Return Cost
            # This balances immediate efficiency with future return liability.
            # Tugs that are "heading home" via this task will have lower return_cost.
            feasible_tugs.sort(key=lambda x: x['marginal_cost'] + 0.3 * x['return_cost'])
            
            subset_tugs = feasible_tugs[:min(len(feasible_tugs), 15)]
            
            local_best_coalition = None
            local_best_metric = float('inf')
            
            # Iterate through coalition sizes
            for r in range(1, min(len(subset_tugs), max_tugs) + 1):
                for combo in combinations(subset_tugs, r):
                    total_hp = sum(t['hp'] for t in combo)
                    if total_hp < req_hp: continue
                    
                    max_arrival = max(t['arrival'] for t in combo)
                    start_time = max(max_arrival, win_start)
                    
                    if start_time > win_end: continue
                    
                    coalition_valid = True
                    combo_marginal_cost = 0.0
                    
                    for t in combo:
                        base_dest_node = num_tasks + abs(tug_states[t['k']]['base_id'])
                        return_time = time_matrix[f"{task_id}_{base_dest_node}"]
                        
                        if start_time + duration + return_time > planning_horizon:
                            coalition_valid = False
                            break
                        
                        combo_marginal_cost += t['marginal_cost']
                        
                    if not coalition_valid: continue
                    
                    # Selection Metric within task: Pure Cost (Marginal)
                    if combo_marginal_cost < local_best_metric:
                        local_best_metric = combo_marginal_cost
                        local_best_coalition = {
                            'tugs': [t['k'] for t in combo],
                            'start_time': start_time,
                            'cost': combo_marginal_cost
                        }
            
            if local_best_coalition:
                # 4c. Global Scoring
                # Urgency Score: Higher is better. (Horizon - Deadline) / Horizon
                # Ranges 0.0 (Deadline at end) to 1.0 (Deadline now)
                urgency_val = (planning_horizon - win_end) / planning_horizon
                
                # Cost Score: Lower is better. Normalized against reference.
                cost_val = local_best_coalition['cost'] / reference_fuel_cost
                
                # Robust Weighting:
                # Urgency: 5.0 (Primary driver to ensure feasibility)
                # Cost: 1.0 (Secondary driver for optimization)
                score = (5.0 * urgency_val) - (1.0 * cost_val)
                
                # Bonus for clearing high-demand tasks early
                if req_hp > avg_hp * 1.5:
                    score += 0.2
                
                if score > best_score:
                    best_score = score
                    best_proposal = AppendTaskOperator(
                        tugboat_ids=local_best_coalition['tugs'],
                        task_id=task_id,
                        start_time=local_best_coalition['start_time']
                    )
    
    return best_proposal, {}