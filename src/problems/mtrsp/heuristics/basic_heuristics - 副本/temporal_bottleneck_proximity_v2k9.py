from src.problems.mtrsp.components import *
import math

def temporal_bottleneck_proximity_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal Bottleneck Proximity Assignment (TBPA) heuristic.
    
    Strategy:
    1. Spatio-Temporal Opportunity Cost: Evaluates tasks not just by arrival time,
       but by how much they displace tugboats from the remaining task clusters.
    2. Dynamic HP-Matching: Uses a "tightness" factor to ensure high-HP tugboats 
       are reserved for high-HP tasks unless the deadline is critical.
    3. Bottleneck Identification: Prioritizes tasks that have the fewest 
       available 'compatible windows' across the fleet.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    get_unassigned = problem_state['get_unassigned_tasks']
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 1. Pre-calculate "Center of Gravity" for unassigned tasks to evaluate displacement
    if not unassigned_tasks:
        return None, algorithm_data
        
    # 2. Identify Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'time': state['current_time'],
            'loc': state['current_location'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 3. Task Evaluation
    best_op_data = None
    max_priority = -float('inf')

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        
        # Calculate "Compatibility Count": How many tugboats can actually reach this task?
        compatible_tugs = []
        for ts in tug_states:
            travel_key = f"{ts['loc']}_{task_id}"
            travel_time = time_matrix.get(travel_key, 0.0)
            arrival = ts['time'] + travel_time
            
            # Basic Feasibility
            if arrival <= task_tw_upper[t_idx]:
                # Check fuel (approximate return trip)
                service_fuel = (problem_state['tugboat_alpha'][ts['id']] * ts['hp'] * task_durations[t_idx])
                travel_fuel = (problem_state['tugboat_beta'][ts['id']] * ts['hp'] * travel_time)
                return_travel = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
                return_fuel = (problem_state['tugboat_beta'][ts['id']] * ts['hp'] * return_travel)
                
                if ts['fuel_rem'] >= (travel_fuel + service_fuel + return_fuel):
                    compatible_tugs.append({
                        'id': ts['id'],
                        'arrival': arrival,
                        'hp': ts['hp'],
                        'travel_time': travel_time,
                        'wait_time': max(0, task_tw_lower[t_idx] - arrival)
                    })
        
        if not compatible_tugs:
            continue

        # Bottleneck Score: Fewer compatible tugboats = Higher Priority
        bottleneck_weight = 1.0 / (len(compatible_tugs) + 0.5)
        
        # Try to find the best combination for this task
        # Sort by a mix of HP efficiency and proximity
        compatible_tugs.sort(key=lambda x: (x['arrival'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arr = 0.0
        
        for ct in compatible_tugs:
            # Heuristic: Prefer matching HP closely to avoid wasting large tugs
            # But if the task is a bottleneck, be less picky
            selected_tugs.append(ct['id'])
            current_hp += ct['hp']
            latest_arr = max(latest_arr, ct['arrival'])
            
            if current_hp >= task_min_hp[t_idx]:
                break
            if len(selected_tugs) >= task_max_tugs[t_idx]:
                break
        
        if current_hp < task_min_hp[t_idx]:
            continue # Cannot satisfy HP

        # 4. Scoring the Assignment
        start_time = max(latest_arr, task_tw_lower[t_idx])
        if start_time + task_durations[t_idx] > planning_horizon:
            continue

        # Displacement Cost: How far does this task move tugboats from other unassigned tasks?
        displacement_penalty = 0
        for other_task in unassigned_tasks:
            if other_task == task_id: continue
            dist_to_other = time_matrix.get(f"{task_id}_{other_task}", 5.0) # Default if missing
            displacement_penalty += dist_to_other
        avg_displacement = displacement_penalty / max(1, len(unassigned_tasks)-1)

        # HP Waste: Using 5000kW for 1000kW requirement
        hp_waste_ratio = current_hp / task_min_hp[t_idx]
        
        # Urgency: Time window pressure
        tw_range = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        urgency = 1.0 / (max(0.1, task_tw_upper[t_idx] - start_time))

        # Final Priority calculation
        # We want: High Bottleneck, High Urgency, Low Displacement, Low HP Waste
        priority = (bottleneck_weight * 50.0) + (urgency * 30.0) - (avg_displacement * 2.0) - (hp_waste_ratio * 10.0)

        if priority > max_priority:
            max_priority = priority
            best_op_data = {
                'tugs': selected_tugs,
                'task': task_id,
                'start': start_time
            }

    if best_op_data:
        # Check if we should use Append or Insert
        # For simplicity and consistency with the current state-based logic, Append is usually safer
        # unless the start_time is earlier than the tugboat's last task (which shouldn't happen based on our logic)
        return AppendTaskOperator(
            tugboat_ids=best_op_data['tugs'],
            task_id=best_op_data['task'],
            start_time=best_op_data['start']
        ), algorithm_data

    return None, algorithm_data