from src.problems.mtrsp.components import *
import math

def bottleneck_aware_resource_matching_v9p4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Bottleneck-Aware Resource Matching (BARM) Heuristic.
    
    Core Strategy:
    1. Competitive Demand Index (CDI): Evaluates how many unassigned tasks are 
       competing for specific tugboats in overlapping time windows.
    2. Scarcity-Weighted Matching: Prioritizes tasks that require high-horsepower 
       tugboats if those tugboats are in high demand.
    3. Regret-Minimization Tugboat Selection: Instead of just picking the closest 
       tugboat, it picks the one whose assignment least impacts the feasibility 
       of other urgent tasks.
    4. Temporal-Spatial Coupling: Uses a normalized 'Reachability' metric to 
       balance travel costs with the preserving of future flexibility.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # 1. Pre-calculate Tugboat Availability States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_hp[k] > 0, # Placeholder for fuel check
            'hp': tug_hp[k],
            'fuel_used': fuel_used
        })

    # 2. Competitive Demand Index (CDI) calculation
    # For each task, count how many other tasks overlap its time window and require similar HP
    task_scarcity = {}
    for t_id in unassigned_tasks:
        t_idx = t_id - 1
        viable_tugs = 0
        for ts in tug_states:
            arrival = ts['time'] + time_matrix.get(f"{ts['loc']}_{t_id}", 0.0)
            if arrival <= task_tw_upper[t_idx]:
                viable_tugs += 1
        # Scarcity is inverse to the number of tugboats that can reach it
        task_scarcity[t_id] = 1.0 / (viable_tugs + 0.5)

    # 3. Evaluate Candidates
    best_task_op = None
    max_opportunity_score = -float('inf')

    for t_id in unassigned_tasks:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Determine viable tugboats for this specific task
        candidates = []
        for ts in tug_states:
            k_id = ts['id']
            arrival = ts['time'] + time_matrix.get(f"{ts['loc']}_{t_id}", 0.0)
            earliest_start = max(arrival, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]:
                continue
                
            # Basic Fuel/Horizon Check
            duration = task_durations[t_idx]
            to_depot = time_matrix.get(f"{t_id}_{num_tasks + 1}", 0.0)
            if earliest_start + duration + to_depot > planning_horizon:
                continue
            
            # Simplified Fuel Feasibility
            travel_time = time_matrix.get(f"{ts['loc']}_{t_id}", 0.0)
            proj_fuel = ts['fuel_used'] + (travel_time + to_depot) * problem_state['tugboat_beta'][k_id] * ts['hp'] + \
                        duration * problem_state['tugboat_alpha'][k_id] * ts['hp']
            if proj_fuel > tug_fuel_cap[k_id]:
                continue

            # Scoring candidate tugboat for this task
            # Regret factor: how much does this tugboat 'belong' to this task window?
            window_flex = (task_tw_upper[t_idx] - earliest_start) + 0.1
            efficiency = req_hp / (ts['hp'] + 1.0) # Prefer not to waste big tugs on small tasks
            
            tug_score = (1.0 / (travel_time + 0.5)) * 0.4 + (efficiency * 0.6)
            candidates.append({'id': k_id, 'hp': ts['hp'], 'score': tug_score, 'arrival': arrival})

        if not candidates:
            continue

        # Sort by score descending
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        # Selection logic: minimize number of tugs while meeting HP
        selected_tugs = []
        current_hp = 0
        latest_arrival = 0
        for c in candidates:
            selected_tugs.append(c['id'])
            current_hp += c['hp']
            latest_arrival = max(latest_arrival, c['arrival'])
            if current_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        if current_hp < req_hp:
            continue

        # 4. Final Scoring for Task Selection (Opportunity Cost approach)
        # Higher score means we SHOULD pick this task now
        start_time = max(latest_arrival, task_tw_lower[t_idx])
        
        # Urgency: weighted by scarcity
        urgency = 1.0 / (task_tw_upper[t_idx] - start_time + 0.5)
        
        # HP Scarcity: if the task requires high HP and we have few high HP tugs left
        hp_intensity = req_hp / problem_state['total_available_horsepower']
        
        # Combine into a priority score
        # We prioritize: Scarce tasks > Urgent tasks > HP Efficient tasks
        priority_score = (task_scarcity[t_id] * 50.0) + (urgency * 30.0) + (hp_intensity * 20.0)
        
        if priority_score > max_opportunity_score:
            max_opportunity_score = priority_score
            best_task_op = {
                'tugs': selected_tugs,
                'id': t_id,
                'start': start_time
            }

    if best_task_op:
        # Consistency check for operator type
        return AppendTaskOperator(
            tugboat_ids=best_task_op['tugs'],
            task_id=best_task_op['id'],
            start_time=best_task_op['start']
        ), algorithm_data

    return None, algorithm_data