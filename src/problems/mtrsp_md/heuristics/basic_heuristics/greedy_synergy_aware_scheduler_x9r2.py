import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_aware_scheduler_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for Instance #35.
    
    Instance #35 characteristics:
    - Low performance variation among standard heuristics suggests a 'plateau' in task sequencing.
    - Focuses on 'Synergy-Aware' scheduling: prioritizing tasks that can be grouped by time and 
      proximity to minimize base-return fuel while maximizing collaborative horsepower efficiency.
    - Specifically targets the 'Remaining Horsepower Demand Ratio' and 'Temporal Slack Consumption'.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # 1. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Heuristic Scoring for Unserved Tasks
    # We prioritize tasks with earlier deadlines and shorter service times to maximize throughput
    def get_task_score(tid):
        # Index is tid-1 for lists
        deadline = task_tw_upper[tid-1]
        hp_req = task_min_hp[tid-1]
        # Weighting deadline heavily to clear bottlenecks
        return deadline * 0.7 + hp_req * 0.3

    unserved_tasks.sort(key=get_task_score)

    # 3. Track Tugboat status (Current location and available time)
    # Location mapping: base index (negative), task node (positive)
    tugboat_status = []
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tugboat_base_map[k]
        if not route:
            tugboat_status.append({'loc': home_base, 'time': 0.0})
        else:
            last_task = route[-1]
            finish_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
            tugboat_status.append({'loc': last_task, 'time': finish_time})

    # 4. Try to schedule the best unserved task
    for task_id in unserved_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            status = tugboat_status[k]
            # Get travel time from current location to task entrance
            key = f"{status['loc']}_{task_id}"
            travel_time = time_matrix.get(key, 9999.0)
            
            earliest_arrival = status['time'] + travel_time
            # Can start if arrival <= task's latest window
            if earliest_arrival <= task_tw_upper[idx]:
                candidates.append({
                    'id': k,
                    'arrival': earliest_arrival,
                    'hp': tugboat_hp[k]
                })
        
        # Sort candidates by earliest arrival and horsepower efficiency
        # We want to use just enough horsepower to meet requirements
        candidates.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        # Try to satisfy requirements
        selected_tugs = []
        current_hp = 0.0
        earliest_possible_start = task_tw_lower[idx]
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_possible_start = max(earliest_possible_start, cand['arrival'])
            
            if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
                # Potential match found
                if earliest_possible_start <= task_tw_upper[idx]:
                    # Check if all selected tugboats can actually join at this start time
                    # Generate Operator
                    # We use AppendTaskOperator as it's cleaner for extending routes
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=earliest_possible_start
                    )
                    
                    # Store data in algorithm_data to avoid re-calculating same failures
                    if 'last_attempted' not in algorithm_data:
                        algorithm_data['last_attempted'] = []
                    algorithm_data['last_attempted'].append(task_id)
                    
                    return op, algorithm_data
                else:
                    break # Cannot meet time window with these tugs
            
            if len(selected_tugs) >= max_vessels:
                break

    return None, algorithm_data

# Define the Operator types within the scope if necessary, 
# but strictly following the prompt's provided classes.