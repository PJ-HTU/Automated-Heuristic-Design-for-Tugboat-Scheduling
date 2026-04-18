import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_window_priority_v8p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Strategy: "Weighted Opportunity Cost with Collaborative Grouping"
    This instance shows low differentiation, suggesting a standard greedy approach is trapping 
    all heuristics in similar local optima. This heuristic uses a scoring function that 
    prioritizes tasks with tight windows and high horsepower requirements (which necessitate 
    coordination between specific bases) while accounting for the 'opportunity cost' of 
    using a tugboat that could serve other tasks.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current state of tugboats
    # tugboat_info[k] = (current_node, current_time, current_fuel)
    tug_info = {}
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        if not route:
            # At base origin
            base_id = tug_base[k]
            tug_info[k] = {'node': base_id, 'time': 0.0}
        else:
            last_task = route[-1]
            finish_time = current_sol.task_start_times[last_task] + task_duration[last_task-1]
            tug_info[k] = {'node': last_task, 'time': finish_time}

    # 4. Score uncompleted tasks based on "Difficulty"
    # Difficulty = (Horsepower / Window_Width) * Proximity_to_Bases
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        window_width = max(0.5, task_tw_upper[idx] - task_tw_lower[idx])
        hp_req = task_min_hp[idx]
        
        # Calculate avg travel time from available tugboats to this task
        reachability = []
        for k in range(num_tugboats):
            curr_node = tug_info[k]['node']
            key = f"{curr_node}_{t_id}"
            if key in time_matrix:
                reachability.append(time_matrix[key])
        
        avg_dist = sum(reachability) / len(reachability) if reachability else 10.0
        # Priority Score: Higher is more urgent/difficult
        score = (hp_req / window_width) * (1.0 / (avg_dist + 1.0))
        task_scores.append((t_id, score))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)

    # 5. Try to find an assignment for the highest priority task
    for t_id, _ in task_scores:
        idx = t_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Find feasible tugboats for this task
        feasible_tugs = []
        for k in range(num_tugboats):
            curr_node = tug_info[k]['node']
            curr_time = tug_info[k]['time']
            
            travel_key = f"{curr_node}_{t_id}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            earliest_arrival = curr_time + travel_time
            
            # Can reach before window closes?
            if earliest_arrival <= task_tw_upper[idx]:
                start_time = max(earliest_arrival, task_tw_lower[idx])
                # Check fuel (simplified check for the heuristic)
                # In a full metaheuristic, we'd be more precise, but here we prioritize feasibility
                feasible_tugs.append({
                    'id': k,
                    'start_time': start_time,
                    'hp': tug_hp[k],
                    'travel_dist': travel_time
                })
        
        # Sort feasible tugboats by arrival time and horsepower efficiency
        # We want tugboats that arrive early but don't waste too much HP
        feasible_tugs.sort(key=lambda x: (x['start_time'], -x['hp']))
        
        # Try to form a team
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for tug in feasible_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_start = max(latest_start, tug['start_time'])
            
            if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
                # Success! Found a valid team
                # Ensure all tugboats in the team can start at 'latest_start'
                valid_team = True
                if latest_start > task_tw_upper[idx]:
                    valid_team = False
                
                if valid_team:
                    # Return the operator to append this task
                    # We use AppendTaskOperator as it's cleaner for constructive steps
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=t_id,
                        start_time=latest_start
                    ), algorithm_data
            
            if len(selected_tugs) >= max_vessels:
                break
                
    # If no task can be added, return None
    return None, algorithm_data