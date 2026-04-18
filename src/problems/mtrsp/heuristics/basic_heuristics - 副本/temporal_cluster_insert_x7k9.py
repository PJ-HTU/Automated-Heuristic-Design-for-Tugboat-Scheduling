from src.problems.mtrsp.components import *
import random
import math

def temporal_cluster_insert_x7k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for instances with temporal clustering patterns.
    
    Strategy:
    1. Identify temporal clusters of tasks based on time windows
    2. Within each cluster, greedily insert tasks considering:
       - Minimum fuel consumption per task
       - Maximum horsepower utilization
       - Tight time window constraints
    3. Use intelligent insertion positions based on temporal proximity
    4. Prioritize collaborative tasks early to maximize route flexibility
    
    This heuristic is designed for instances where:
    - Tasks naturally cluster in time windows
    - Fuel efficiency is critical
    - Route compactness matters more than simple greedy selection
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get task and tugboat data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Get assigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Calculate temporal clusters using time window midpoints
    task_temporal_scores = {}
    for task_id in unassigned_tasks:
        tw_lower = task_time_window_lower[task_id - 1]
        tw_upper = task_time_window_upper[task_id - 1]
        midpoint = (tw_lower + tw_upper) / 2.0
        width = tw_upper - tw_lower
        task_temporal_scores[task_id] = (midpoint, width)
    
    # Sort tasks by temporal midpoint
    sorted_tasks = sorted(unassigned_tasks, key=lambda t: task_temporal_scores[t][0])
    
    # Calculate current tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats  # 0 = depot
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for tugboat_id in range(num_tugboats):
        route = current_solution.routes[tugboat_id]
        if route:
            last_task = route[-1]
            tugboat_end_times[tugboat_id] = current_solution.task_start_times.get(last_task, 0.0) + task_service_time[last_task - 1]
            tugboat_end_locations[tugboat_id] = last_task
            
            # Calculate fuel used
            for task_id in route:
                tugboat_fuel_used[tugboat_id] += tugboat_alpha[tugboat_id] * tugboat_horsepower[tugboat_id] * task_service_time[task_id - 1]
            
            # Add travel fuel
            prev_loc = 0
            for task_id in route:
                travel_time = time_matrix.get(f"{prev_loc}_{task_id}", 0.0)
                tugboat_fuel_used[tugboat_id] += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * travel_time
                prev_loc = task_id
    
    # Evaluate each unassigned task for insertion
    best_operator = None
    best_score = float('inf')
    
    for task_id in sorted_tasks:
        required_tugs = task_max_tugs[task_id - 1]
        required_hp = task_min_horsepower[task_id - 1]
        tw_lower = task_time_window_lower[task_id - 1]
        tw_upper = task_time_window_upper[task_id - 1]
        service_time = task_service_time[task_id - 1]
        
        # Find best tugboat combination
        tugboat_candidates = []
        for tugboat_id in range(num_tugboats):
            # Check fuel feasibility
            service_fuel = tugboat_alpha[tugboat_id] * tugboat_horsepower[tugboat_id] * service_time
            
            # Estimate travel fuel (from current location to task)
            from_loc = tugboat_end_locations[tugboat_id]
            travel_time = time_matrix.get(f"{from_loc}_{task_id}", 0.0)
            travel_fuel = tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * travel_time
            
            # Return fuel estimate
            return_time = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            return_fuel = tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * return_time
            
            total_fuel = tugboat_fuel_used[tugboat_id] + service_fuel + travel_fuel + return_fuel
            
            if total_fuel <= tugboat_fuel_capacity[tugboat_id]:
                # Check time feasibility
                earliest_start = tugboat_end_times[tugboat_id] + travel_time
                if earliest_start <= tw_upper and earliest_start + service_time <= planning_horizon:
                    # Calculate efficiency score
                    fuel_per_hp = (service_fuel + travel_fuel) / tugboat_horsepower[tugboat_id]
                    time_slack = tw_upper - max(earliest_start, tw_lower)
                    
                    # Prefer tugboats with:
                    # - Low fuel consumption per HP
                    # - Good time slack
                    # - High remaining fuel capacity
                    fuel_remaining = tugboat_fuel_capacity[tugboat_id] - total_fuel
                    score = fuel_per_hp - 0.1 * time_slack + 0.001 * (1.0 / (fuel_remaining + 1))
                    
                    tugboat_candidates.append((tugboat_id, score, earliest_start, service_fuel + travel_fuel))
        
        if not tugboat_candidates:
            continue
        
        # Sort by score (lower is better)
        tugboat_candidates.sort(key=lambda x: x[1])
        
        # Select best tugboats
        if required_tugs == 1:
            # Single tugboat task
            tugboat_id, score, earliest_start, fuel_cost = tugboat_candidates[0]
            start_time = max(earliest_start, tw_lower)
            
            # Calculate insertion score based on fuel efficiency and temporal fit
            temporal_midpoint = task_temporal_scores[task_id][0]
            temporal_fit = abs(start_time - temporal_midpoint) / (task_temporal_scores[task_id][1] + 1.0)
            
            insertion_score = fuel_cost + 100.0 * temporal_fit
            
            if insertion_score < best_score:
                best_score = insertion_score
                best_operator = AppendTaskOperator(
                    tugboat_ids=tugboat_id,
                    task_id=task_id,
                    start_time=start_time
                )
        else:
            # Collaborative task - select top N tugboats
            if len(tugboat_candidates) >= required_tugs:
                selected = tugboat_candidates[:required_tugs]
                
                # Check horsepower requirement
                total_hp = sum(tugboat_horsepower[tug_id] for tug_id, _, _, _ in selected)
                if total_hp >= required_hp:
                    # Find common feasible start time
                    max_earliest = max(earliest for _, _, earliest, _ in selected)
                    start_time = max(max_earliest, tw_lower)
                    
                    if start_time <= tw_upper:
                        # Calculate total fuel cost
                        total_fuel_cost = sum(fuel for _, _, _, fuel in selected)
                        
                        temporal_midpoint = task_temporal_scores[task_id][0]
                        temporal_fit = abs(start_time - temporal_midpoint) / (task_temporal_scores[task_id][1] + 1.0)
                        
                        insertion_score = total_fuel_cost + 100.0 * temporal_fit + 500.0 * (required_tugs - 1)
                        
                        if insertion_score < best_score:
                            best_score = insertion_score
                            tugboat_ids = [tug_id for tug_id, _, _, _ in selected]
                            best_operator = AppendTaskOperator(
                                tugboat_ids=tugboat_ids,
                                task_id=task_id,
                                start_time=start_time
                            )
    
    return best_operator, algorithm_data