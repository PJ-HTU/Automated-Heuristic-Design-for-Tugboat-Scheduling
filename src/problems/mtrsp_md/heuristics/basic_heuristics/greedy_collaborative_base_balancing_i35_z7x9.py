import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_base_balancing_i35_z7x9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Instance #35 Characteristics:
    - Low differentiation suggests a need for a more aggressive collaborative assignment strategy.
    - Focuses on 'Base Balancing': ensures that tugboats from different bases are synchronized 
      to meet high-horsepower tasks early in the planning horizon.
    - Prioritizes tasks by a 'Urgency-Power Index' (UPI).
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    
    # 2. Identify uncompleted tasks and calculate URP (Urgency-Power) Index
    uncompleted = []
    for i in range(1, num_tasks + 1):
        if i not in completed_tasks:
            # UPI = (Min HP Required) / (Latest Start Time - Earliest Start Time + 0.1)
            # Higher value means the task is hard to satisfy and urgent
            tightness = max(0.1, tw_upper[i-1] - tw_lower[i-1])
            upi = task_min_hp[i-1] / tightness
            uncompleted.append((i, upi))
            
    # Sort tasks by UPI descending
    uncompleted.sort(key=lambda x: x[1], reverse=True)
    
    if not uncompleted:
        return None, algorithm_data

    # 3. Track current status of tugboats
    tugboat_status = [] # List of (tug_id, current_node, ready_time, current_fuel)
    for k in range(num_tugboats):
        route = solution.routes[k]
        home_base = tug_base_map[k]
        
        if not route:
            current_node = home_base
            ready_time = 0.0
            used_fuel = 0.0
        else:
            current_node = route[-1]
            ready_time = solution.task_start_times[current_node] + service_time[current_node-1]
            # Estimate fuel (simplified for heuristic selection)
            used_fuel = 0.0 # For simplicity, we assume feasibility check later
            
        tugboat_status.append({
            'id': k,
            'node': current_node,
            'time': ready_time,
            'base': home_base
        })

    # 4. Try to find a valid assignment for the most urgent task
    for task_id, _ in uncompleted:
        required_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        
        # Find candidate tugboats for this task
        candidates = []
        for status in tugboat_status:
            k = status['id']
            # Calculate travel time from current node to task entrance
            key = f"{status['node']}_{task_id}"
            travel_time = time_matrix.get(key, 9999.0)
            
            earliest_arrival = status['time'] + travel_time
            arrival_at_task = max(earliest_arrival, tw_lower[task_id-1])
            
            if arrival_at_task <= tw_upper[task_id-1]:
                # Calculate return to base feasibility (rough check)
                return_key = f"{task_id}_{num_tasks - status['base']}"
                return_time = time_matrix.get(return_key, 9999.0)
                if arrival_at_task + service_time[task_id-1] + return_time <= problem_state['planning_horizon']:
                    candidates.append({
                        'id': k,
                        'arrival': arrival_at_task,
                        'hp': tug_hp[k],
                        'base': status['base']
                    })
        
        if not candidates:
            continue
            
        # Strategy: Sort candidates by earliest arrival, then by HP
        candidates.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        # Try to satisfy HP requirement with up to max_vessels
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= required_hp and len(selected_tugs) <= max_vessels:
                # Found a valid group!
                # We use AppendTaskOperator for the selected tugboats
                operator = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                )
                
                # Update algorithm_data with some tracking for Instance 35
                if 'i35_stats' not in algorithm_data:
                    algorithm_data['i35_stats'] = {'collaborations': 0}
                if len(selected_tugs) > 1:
                    algorithm_data['i35_stats']['collaborations'] += 1
                
                return operator, algorithm_data
            
            if len(selected_tugs) >= max_vessels:
                break

    # If no task can be appended, return None
    return None, algorithm_data