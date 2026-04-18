from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def stable_cost_aware_v7x9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Stable Cost-Aware Heuristic (SCAH).
    
    A constructive heuristic designed to reduce performance variability across MTRSP-MB instances.
    
    Key Improvements:
    1.  **Cost-Benefit Scoring**: Explicitly balances task urgency against fuel consumption in the 
        selection criteria. This prevents "panic" assignments where urgent tasks burn excessive fuel,
        leaving no resources for later tasks.
    2.  **Optimal Coalition Formation**: Instead of greedily accumulating tugboats until HP is met, 
        this algorithm generates tugboat combinations to find the most fuel-efficient subset 
        that satisfies the horsepower constraint.
    3.  **Expanded Candidate Search**: Evaluates a broader pool of urgent tasks (top 15) rather than 
        just the single most urgent one, avoiding local optima caused by specific task geometries.
    4.  **Robust Feasibility Checks**: Maintains strict validation for Base Capacity, Time Windows, 
        Planning Horizon, and Return-to-Base fuel requirements.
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
    tugboat_alpha = problem_state['tugboat_alpha'] # Service fuel rate
    tugboat_beta = problem_state['tugboat_beta']   # Travel fuel rate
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

    # 3. Calculate Tugboat States
    # We need: current location (node), current time, current fuel consumed, and base usage counts
    tug_states = []
    # Map base index (0..p-1) to usage count
    base_departure_counts = {} 
    
    # Initialize base counts
    for b_idx in range(len(base_capacity)):
        base_departure_counts[b_idx] = 0
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k] # e.g. -1
        base_idx = abs(base_id) - 1          # e.g. 0
        
        hp = tugboat_horsepower[k]
        alpha = tugboat_alpha[k]
        beta = tugboat_beta[k]
        
        curr_fuel = 0.0
        curr_time = 0.0
        
        if not routes[k]:
            # At base
            curr_node = str(base_id)
        else:
            base_departure_counts[base_idx] += 1
            # Re-simulate route to get exact time and fuel
            prev_node = str(base_id)
            curr_time = 0.0
            
            for t_id in routes[k]:
                # Travel
                travel_key = f"{prev_node}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0) 
                
                curr_fuel += t_travel * beta * hp
                
                # Service
                s_start = task_start_times[t_id]
                s_dur = task_service_time[t_id - 1]
                
                # Wait time does not consume fuel (engine off/idling negligible in this model)
                # But time advances to start + duration
                curr_fuel += s_dur * alpha * hp
                curr_time = s_start + s_dur
                prev_node = str(t_id)
                
            curr_node = prev_node
            
        tug_states.append({
            'k': k,
            'node': curr_node,
            'time': curr_time,
            'fuel': curr_fuel,
            'base_id': base_id,
            'base_idx': base_idx,
            'hp': hp,
            'beta': beta,
            'alpha': alpha,
            'is_at_base': (len(routes[k]) == 0)
        })

    # 4. Sort tasks by urgency (Latest Start Time)
    # Tasks ending sooner are more critical
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    best_proposal = None
    best_score = -float('inf')
    
    # Search top N urgent tasks to find the best global move
    # Expanding search depth improves stability against local optima
    search_depth = min(len(uncompleted_tasks_ids), 15)
    candidate_tasks = uncompleted_tasks_ids[:search_depth]
    
    for task_id in candidate_tasks:
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        win_start = task_time_window_lower[t_idx]
        win_end = task_time_window_upper[t_idx]
        duration = task_service_time[t_idx]
        
        # 4a. Identify Feasible Tugboats for this task
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['k']
            
            # Check Base Capacity for new departures
            if tug['is_at_base']:
                if base_departure_counts[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                    continue
            
            # Travel Time Check
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix:
                continue
            travel_time = time_matrix[travel_key]
            
            arrival_at_task = tug['time'] + travel_time
            
            # Earliest possible start for THIS tug
            earliest_start = max(arrival_at_task, win_start)
            
            # Constraint: Must arrive before window closes
            if earliest_start > win_end:
                continue
            
            # Constraint: Task completion within horizon
            if earliest_start + duration > planning_horizon:
                continue
                
            # Constraint: Return to base feasibility
            # Tug must return to ITS OWN base destination: n + abs(base_id)
            base_dest_node = num_tasks + abs(tug['base_id'])
            return_key = f"{task_id}_{base_dest_node}"
            if return_key not in time_matrix:
                continue
            return_time = time_matrix[return_key]
            
            if earliest_start + duration + return_time > planning_horizon:
                continue
                
            # Constraint: Fuel Feasibility
            # Fuel = Current + Travel + Service + Return
            fuel_to_task = travel_time * tug['beta'] * tug['hp']
            fuel_service = duration * tug['alpha'] * tug['hp']
            fuel_return = return_time * tug['beta'] * tug['hp']
            
            total_fuel_needed = tug['fuel'] + fuel_to_task + fuel_service + fuel_return
            
            if total_fuel_needed > tugboat_fuel_capacity[k]:
                continue
                
            feasible_tugs.append({
                'k': k,
                'hp': tug['hp'],
                'arrival': arrival_at_task,
                'fuel_cost_marginal': fuel_to_task + fuel_service, # Cost to perform this task
                'earliest_local': earliest_start
            })
        
        if not feasible_tugs:
            continue
            
        # 4b. Form Coalitions (Tugboat Combinations)
        # We need a subset of feasible_tugs such that sum(hp) >= req_hp and size <= max_tugs
        
        # Optimization: Sort by marginal fuel cost to prioritize efficient tugs
        feasible_tugs.sort(key=lambda x: x['fuel_cost_marginal'])
        
        # Limit the subset to check combinations to avoid combinatorial explosion
        # Top 12 cheapest tugs are sufficient for small coalition sizes
        subset_tugs = feasible_tugs[:12]
        
        valid_coalitions = []
        
        # Generate combinations of size 1 to max_tugs
        for r in range(1, min(len(subset_tugs), max_tugs) + 1):
            for combo in combinations(subset_tugs, r):
                
                # Check HP
                total_hp = sum(t['hp'] for t in combo)
                if total_hp < req_hp:
                    continue
                    
                # Check Time Synchronization
                # The task start time is determined by the latest arrival among the group
                max_arrival = max(t['arrival'] for t in combo)
                start_time = max(max_arrival, win_start)
                
                if start_time > win_end:
                    continue
                
                # Verify feasibility for all members at this synchronized start time
                coalition_possible = True
                coalition_fuel_cost = 0.0
                
                for t in combo:
                    # Re-check horizon with the synchronized start time
                    base_dest_node = num_tasks + abs(tug_states[t['k']]['base_id'])
                    return_time = time_matrix[f"{task_id}_{base_dest_node}"]
                    
                    if start_time + duration + return_time > planning_horizon:
                        coalition_possible = False
                        break
                        
                    coalition_fuel_cost += t['fuel_cost_marginal']
                    
                if coalition_possible:
                    valid_coalitions.append({
                        'tugs': [t['k'] for t in combo],
                        'start_time': start_time,
                        'cost': coalition_fuel_cost,
                        'hp_surplus': total_hp - req_hp
                    })
        
        if not valid_coalitions:
            continue
            
        # 4c. Select Best Coalition for this Task
        # Criteria: Lowest Cost, then break ties with HP surplus (minimize waste)
        best_coalition_for_task = min(valid_coalitions, key=lambda x: (x['cost'], x['hp_surplus']))
        
        # 4d. Calculate Global Score
        # Score = Urgency_Weight * Urgency - Cost_Weight * Fuel_Cost
        
        # Urgency: Hours remaining until deadline (Larger = Less Urgent, so we invert or subtract)
        # We want higher score for tighter deadline.
        # Range: 0 to 24 (approx).
        urgency_metric = planning_horizon - win_end 
        
        # Weights
        # Urgency Weight: 100.0 (Priority)
        # Fuel Weight: 0.5 (Secondary, but significant enough to distinguish choices)
        # Note: Fuel values can be large (e.g., 500-2000 kg). 
        # 100 * 24 = 2400. 0.5 * 1000 = 500. 
        # This balance ensures we do the urgent task, but efficiently.
        
        score = (100.0 * urgency_metric) - (0.5 * best_coalition_for_task['cost'])
        
        if score > best_score:
            best_score = score
            best_proposal = AppendTaskOperator(
                tugboat_ids=best_coalition_for_task['tugs'],
                task_id=task_id,
                start_time=best_coalition_for_task['start_time']
            )

    return best_proposal, {}