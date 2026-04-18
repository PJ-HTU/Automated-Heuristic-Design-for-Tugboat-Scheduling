import math
import random
from typing import List, Dict, Union, Tuple

def greedy_slack_collaborative_m4b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    Strategy: "Global Tightest Slack First" with collaborative tugboat assignment.
    
    This heuristic focuses on tasks that have the most restricted time windows relative 
    to their geographic accessibility from available bases. It attempts to bundle 
    higher-horsepower tugboats to clear high-demand tasks early in the planning horizon.
    """
    
    # 1. Extract Input Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate "Slack-Accessibility Score" for each uncompleted task
    # Score = (Latest Start - Earliest Start) * (Min Travel Time from any base)
    task_scores = []
    for t_idx in uncompleted_tasks:
        # Task IDs in matrix are 1-indexed for tasks
        tid = t_idx + 1
        min_travel_from_base = float('inf')
        for b_idx in range(1, num_bases + 1):
            key = f"-{b_idx}_{tid}"
            if key in time_matrix:
                min_travel_from_base = min(min_travel_from_base, time_matrix[key])
        
        slack = tw_upper[t_idx] - tw_lower[t_idx]
        # We want small slack and small travel time to be high priority
        score = (slack + 0.1) * (min_travel_from_base + 0.5)
        task_scores.append((score, t_idx))
    
    # Sort tasks by score ascending (tightest/closest first)
    task_scores.sort()
    
    # 4. Track current state of tugboats
    # For each tugboat, find its current location and available time
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [tug_base[k] for k in range(num_tugboats)] # Start at base node (negative)
    tugboat_fuel_used = [0.0] * num_tugboats
    
    # Update state based on current routes
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        if not route:
            tugboat_times[k] = 0.0
            tugboat_locs[k] = home_base
        else:
            last_task_idx = route[-1]
            last_task_id = last_task_idx + 1
            start_time = current_sol.task_start_times[last_task_idx]
            tugboat_times[k] = start_time + service_time[last_task_idx]
            tugboat_locs[k] = last_task_id
            
            # Estimate fuel (simplified for heuristic selection)
            # In a real scenario, we'd sum all legs, but here we just need a delta
            # This is handled by the solution's internal state usually.

    # 5. Try to assign the best task
    for _, t_idx in task_scores:
        tid = t_idx + 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Calculate arrival time at task tid from current loc
            curr_loc = tugboat_locs[k]
            travel_key = f"{curr_loc}_{tid}"
            
            if travel_key in time_matrix:
                travel_time = time_matrix[travel_key]
                arrival_time = max(tw_lower[t_idx], tugboat_times[k] + travel_time)
                
                if arrival_time <= tw_upper[t_idx]:
                    # Check fuel (rough estimate: travel + service)
                    service_fuel = alpha[k] * tug_hp[k] * service_time[t_idx]
                    travel_fuel = beta[k] * tug_hp[k] * travel_time
                    
                    # Also must consider return to base eventually
                    home_base_idx = abs(tug_base[k])
                    return_key = f"{tid}_{num_tasks + home_base_idx}"
                    return_fuel = beta[k] * tug_hp[k] * time_matrix.get(return_key, 0)
                    
                    if service_fuel + travel_fuel + return_fuel < fuel_cap[k]:
                        candidates.append({
                            'id': k,
                            'arrival': arrival_time,
                            'hp': tug_hp[k]
                        })
        
        if not candidates:
            continue
            
        # Sort candidates by arrival time, then by horsepower descending
        candidates.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        # Try to satisfy HP requirement with up to max_vessels
        selected_tugs = []
        current_hp = 0.0
        earliest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_start = max(earliest_start, cand['arrival'])
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        if current_hp >= req_hp:
            # Found a valid assignment
            return AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=t_idx,
                start_time=earliest_start
            ), algorithm_data

    # No task could be assigned
    return None, algorithm_data