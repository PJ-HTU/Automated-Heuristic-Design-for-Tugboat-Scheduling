from src.problems.mtrsp.components import *
import numpy as np

def greedy_synergy_priority_scheduling_x7v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    A specialized heuristic designed for instances with low differentiation (like Instance #31).
    Strategy: Focuses on 'Greedy Synergy'. 
    It prioritizes tasks with high horsepower requirements relative to the available tugboat pool 
    but selects tugboats based on minimizing the incremental fuel and time 'gap'.
    Specifically, it looks for the 'tightest fit' in terms of time windows to preserve 
    flexibility for later tasks.
    """
    # 1. Extract environment information
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    
    # 2. Heuristic Logic: Rank unassigned tasks by a "Synergy Difficulty" score
    # High score = high horsepower requirement + tight time window
    task_scores = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        hp_req = task_min_hp[idx]
        tw_width = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        # Instance 31 often benefits from clearing high-demand tasks early
        score = hp_req / tw_width 
        task_scores.append((score, t_id))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)

    # 3. Try to find a feasible assignment for the highest priority tasks
    for _, t_id in task_scores:
        idx = t_id - 1
        req_hp = task_min_hp[idx]
        max_t = task_max_tugs[idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            arrival_time = problem_state['compute_arrival_time'](k, t_id)
            # Earliest start is max of arrival and window lower bound
            start_time = max(arrival_time, task_tw_lower[idx])
            
            if start_time <= task_tw_upper[idx]:
                # Calculate "cost" of using this tugboat: travel time + fuel overhead
                tug_state = problem_state['get_tugboat_state'](k)
                curr_loc = tug_state['current_location']
                
                # Use time_matrix keys
                loc_key = f"{curr_loc}_{t_id}" if curr_loc != 0 else f"0_{t_id}"
                travel_time = problem_state['time_matrix'].get(loc_key, 999)
                
                # Check fuel feasibility (approximate)
                fuel_used = problem_state['get_tugboat_fuel_used'](k)
                if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                    tugboat_candidates.append({
                        'id': k,
                        'start_time': start_time,
                        'hp': tug_hp[k],
                        'travel_time': travel_time
                    })
        
        # Sort candidates by those who arrive closest to the window start (minimize idle time)
        tugboat_candidates.sort(key=lambda x: x['start_time'])
        
        # Try to satisfy HP requirement using up to max_t tugboats
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_t:
                    # Found a valid group!
                    # Final check: can all tugboats in this group actually start at 'latest_arrival'?
                    # (In this simplified heuristic, we assume yes if they arrive before window upper)
                    if latest_arrival <= task_tw_upper[idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=t_id,
                            start_time=latest_arrival
                        ), algorithm_data
                break # Move to next task if this group exceeds max_t
            
            if len(selected_tugs) >= max_t:
                break # Cannot satisfy HP with this many tugboats

    # If no task can be appended
    return None, algorithm_data