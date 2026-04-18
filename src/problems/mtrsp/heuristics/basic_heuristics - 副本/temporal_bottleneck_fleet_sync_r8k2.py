from src.problems.mtrsp.components import *
import math

def temporal_bottleneck_fleet_sync_r8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal Bottleneck Fleet Synchronization Heuristic.
    
    Strategy:
    1. Identify 'Bottleneck' tasks where the number of feasible tugboats is decreasing rapidly.
    2. Use 'Marginal Horsepower Efficiency' to select tugboat combinations that satisfy 
       HP requirements with minimum total fleet displacement and excess capacity waste.
    3. Implement a 'Fleet Frontier' lookahead to prevent tugboats from drifting too far 
       from high-density task clusters.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_solution)
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract parameters
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    
    # 1. Update Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k, current_solution)
        fuel_used = problem_state['get_tugboat_fuel_used'](k, current_solution)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_hp[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 2. Analyze Tasks and Fleet Compatibility
    task_candidates = []
    for tid in unassigned_tasks:
        idx = tid - 1
        feasible_tugs = []
        
        for k_state in tug_states:
            kid = k_state['id']
            # Calculate arrival
            loc_from = k_state['loc']
            key = f"{loc_from}_{tid}" if loc_from != 0 else f"0_{tid}"
            travel_time = time_matrix.get(key, 0.0)
            arrival = k_state['time'] + travel_time
            
            # Basic feasibility check
            if arrival <= task_tw_upper[idx]:
                # Check fuel (estimate)
                ret_key = f"{tid}_{num_tasks + 1}"
                ret_time = time_matrix.get(ret_key, 0.0)
                
                service_fuel = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[idx]
                transit_fuel = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + ret_time)
                
                if problem_state['get_tugboat_fuel_used'](kid, current_solution) + service_fuel + transit_fuel <= tug_fuel_cap[kid]:
                    feasible_tugs.append({
                        'id': kid,
                        'arrival': arrival,
                        'hp': tug_hp[kid],
                        'travel_dist': travel_time
                    })
        
        if not feasible_tugs:
            continue
            
        # Calculate Task Bottleneck Score
        # Smallest slack among all feasible tugboats
        min_arrival = min(t['arrival'] for t in feasible_tugs)
        slack = task_tw_upper[idx] - max(min_arrival, task_tw_lower[idx])
        
        # Density: how many tugboats can actually reach this task
        tug_density = len(feasible_tugs)
        
        # Priority score: low slack and low tug density increase priority
        priority = (1.0 / (slack + 0.5)) * 10.0 + (1.0 / (tug_density + 0.1)) * 5.0
        
        task_candidates.append({
            'tid': tid,
            'feasible_tugs': feasible_tugs,
            'priority': priority,
            'min_hp': task_min_hp[idx],
            'max_tugs': task_max_tugs[idx],
            'tw_lower': task_tw_lower[idx],
            'tw_upper': task_tw_upper[idx]
        })

    if not task_candidates:
        return None, algorithm_data

    # Sort tasks by bottleneck priority
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)

    # 3. Selection with Marginal Horsepower Efficiency
    for task in task_candidates:
        idx = task['tid'] - 1
        # Sort tugboats for this task: primary by arrival (sync), secondary by HP (efficiency)
        # We prefer tugboats that arrive early but also don't waste massive HP
        tugs = task['feasible_tugs']
        
        # Try to find the best combination
        # Sort by arrival to keep fleet synchronized
        tugs.sort(key=lambda x: x['arrival'])
        
        best_combo = None
        min_excess_hp = float('inf')
        
        # Greedy search for a combination that satisfies HP and synchronization
        for i in range(len(tugs)):
            current_combo = []
            current_hp = 0
            latest_arr = 0
            
            for j in range(i, len(tugs)):
                current_combo.append(tugs[j])
                current_hp += tugs[j]['hp']
                latest_arr = max(latest_arr, tugs[j]['arrival'])
                
                if current_hp >= task['min_hp']:
                    if len(current_combo) <= task['max_tugs']:
                        start_time = max(latest_arr, task['tw_lower'])
                        if start_time <= task['tw_upper']:
                            excess = current_hp - task['min_hp']
                            # We found a valid combo. Is it efficient?
                            if excess < min_excess_hp:
                                min_excess_hp = excess
                                best_combo = (current_combo, start_time)
                    break # Stop adding tugs to this specific starting-point combo
            
            if best_combo and min_excess_hp < 1000: # Threshold for efficiency
                break

        if best_combo:
            selected_tug_ids = [t['id'] for t in best_combo[0]]
            start_time = best_combo[1]
            
            # Determine if we should append or insert
            # Because we base calculations on current end-times, Append is usually feasible
            return AppendTaskOperator(
                tugboat_ids=selected_tug_ids if len(selected_tug_ids) > 1 else selected_tug_ids[0],
                task_id=task['tid'],
                start_time=start_time
            ), algorithm_data

    return None, algorithm_data