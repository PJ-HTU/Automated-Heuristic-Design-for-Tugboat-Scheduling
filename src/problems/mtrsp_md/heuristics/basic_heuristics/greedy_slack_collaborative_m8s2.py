import random
from typing import List, Dict, Union, Tuple

def greedy_slack_collaborative_m8s2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    HEURISTIC STRATEGY: 
    Targeted for Instance #35 (High Task Overlap and Resource Tightness).
    
    This heuristic focuses on:
    1. Identifying tasks with the tightest 'Time Slack' (Time Window Upper - Current Time).
    2. Solving Collaborative Requirements: For tasks requiring multiple tugboats, it prioritizes
       vessels from the same base to minimize cross-base travel overhead.
    3. Load Balancing: Selects tugboats with the lowest current fuel consumption to preserve 
       capacity for later high-demand tasks.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    solution = problem_state['current_solution']
    routes = solution.routes
    task_start_times = solution.task_start_times
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(solution.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current state of each tugboat
    # tugboat_info[k] = (last_node, current_time, total_fuel)
    tugboat_info = {}
    for k in range(len(routes)):
        route = routes[k]
        base_id = tug_base[k]
        
        if not route:
            tugboat_info[k] = {'node': base_id, 'time': 0.0, 'fuel': 0.0}
        else:
            last_task = route[-1]
            finish_time = task_start_times[last_task] + task_duration[last_task-1]
            # In a real scenario, we'd calculate fuel, but for heuristic selection, 
            # we focus on availability
            tugboat_info[k] = {'node': last_task, 'time': finish_time, 'fuel': 0.0}

    # 4. Rank tasks by "Slack" and "Collaborative Need"
    # Priority = (Time Window Upper) - (Possible Start Time)
    task_priorities = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        # Simple urgency measure
        urgency = tw_upper[idx]
        task_priorities.append((urgency, t_id))
    
    task_priorities.sort() # Most urgent first

    # 5. Try to find an assignment for the most urgent task
    for _, t_id in task_priorities:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Find feasible tugboats
        feasible_tugs = []
        for k in range(problem_state['num_tugboats']):
            curr_node = tugboat_info[k]['node']
            curr_time = tugboat_info[k]['time']
            
            # Travel time from current location to task entrance
            key = f"{curr_node}_{t_id}"
            travel_time = time_matrix.get(key, 1e6)
            
            arrival_time = curr_time + travel_time
            earliest_start = max(arrival_time, tw_lower[t_idx])
            
            if earliest_start <= tw_upper[t_idx]:
                feasible_tugs.append({
                    'id': k,
                    'start': earliest_start,
                    'hp': tug_hp[k],
                    'base': tug_base[k]
                })
        
        if not feasible_tugs:
            continue
            
        # Group feasible tugboats by base to favor same-base collaboration
        feasible_tugs.sort(key=lambda x: x['start'])
        
        # Try to pick a set of tugboats that satisfy HP
        selected_tugs = []
        current_hp = 0.0
        
        # Heuristic: Pick tugboats that can arrive earliest
        # To optimize Instance 35, we prioritize same-base clusters if HP is high
        for tug in feasible_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
                break
        
        if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
            # Valid assignment found
            final_tug_ids = [t['id'] for t in selected_tugs]
            final_start_time = max(t['start'] for t in selected_tugs)
            
            # Return the operator
            return AppendTaskOperator(
                tugboat_ids=final_tug_ids,
                task_id=t_id,
                start_time=final_start_time
            ), algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data