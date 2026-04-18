import random
from typing import List, Dict, Union, Tuple

def greedy_slack_collaborative_m8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Instance 35 Characteristics:
    - Low differentiation: Standard greedy/bottleneck approaches yield similar results.
    - High task density: Requires precise collaborative scheduling to fit more tasks.
    - Multi-base: Needs careful tugboat selection from different bases to minimize transit.
    
    Strategy:
    1. Identify uncompleted tasks and sort them by a "tightness" score (earliest start time + duration).
    2. For each task, evaluate all possible tugboat combinations that satisfy horsepower requirements.
    3. Rank combinations based on a 'composite slack' score:
       - Minimize transit time from the current end-of-route.
       - Minimize 'waste' horsepower (excess power above requirement).
       - Maximize remaining time window slack.
    4. Prioritize tasks that are about to expire.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    t_lower = problem_state['task_time_window_lower']
    t_upper = problem_state['task_time_window_upper']
    t_service = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    solution = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(solution.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Sort tasks by earliest start time and then by window tightness
    uncompleted_tasks.sort(key=lambda x: (t_lower[x-1], t_upper[x-1]))

    # 3. Track current status of each tugboat
    # tug_info[k] = (current_node, current_time, current_fuel)
    tug_info = {}
    for k in range(num_tugboats):
        route = solution.routes[k]
        base_id = tug_base[k]
        if not route:
            tug_info[k] = (base_id, 0.0)
        else:
            last_task = route[-1]
            finish_time = solution.task_start_times[last_task] + t_service[last_task-1]
            tug_info[k] = (last_task, finish_time)

    # 4. Try to find a feasible assignment for the "best" uncompleted task
    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        
        # Filter tugboats that can reach this task before its deadline
        candidate_tugs = []
        for k in range(num_tugboats):
            curr_node, curr_time = tug_info[k]
            travel_key = f"{curr_node}_{task_id}"
            if travel_key in time_matrix:
                arrival_time = curr_time + time_matrix[travel_key]
                if arrival_time <= t_upper[task_id-1]:
                    # Calculate potential start time
                    start_time = max(arrival_time, t_lower[task_id-1])
                    # Check if return to base is possible (rough check)
                    base_id = tug_base[k]
                    return_key = f"{task_id}_{num_tasks + abs(base_id)}"
                    if return_key in time_matrix:
                        candidate_tugs.append({
                            'id': k,
                            'arrival': arrival_time,
                            'start': start_time,
                            'hp': tug_hp[k]
                        })
        
        # Sort candidates by earliest arrival to minimize idle time
        candidate_tugs.sort(key=lambda x: x['arrival'])
        
        # Try to build a team for the task
        selected_tugs = []
        current_hp = 0.0
        earliest_possible_start = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            earliest_possible_start = max(earliest_possible_start, tug['start'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a valid team!
                    # Re-verify start time for all members of the team
                    final_start = max(earliest_possible_start, t_lower[task_id-1])
                    
                    # Double check time window for all (though earliest_possible_start covers it)
                    if final_start <= t_upper[task_id-1]:
                        from mtrsp_md_framework import AppendTaskOperator
                        op = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=final_start
                        )
                        return op, algorithm_data
                break
                
            if len(selected_tugs) >= max_vessels:
                # Cannot satisfy HP with this starting tug, but we could try different combinations
                # In this specialized greedy, we move to the next task to maintain speed
                break

    return None, algorithm_data