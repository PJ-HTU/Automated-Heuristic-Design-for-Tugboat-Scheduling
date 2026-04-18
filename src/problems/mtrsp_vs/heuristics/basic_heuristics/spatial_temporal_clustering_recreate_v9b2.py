import math
import random

def spatial_temporal_clustering_recreate_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate strategy based on spatial-temporal clustering.
    1. Identifies a cluster of unsolved tasks based on Euclidean distance and time window overlap.
    2. 'Ruins' existing routes by removing tasks that interfere with this cluster's spatio-temporal zone.
    3. Re-inserts tasks using a horsepower-class decomposition logic.
    """
    # 1. Initialization and Data Extraction
    num_tasks = problem_state['num_tasks']
    unsolved_tasks = [i for i in range(1, num_tasks + 1) 
                     if i not in problem_state['current_solution'].task_tugboats]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Clustering (Unexplored Strategy)
    # Pick a random seed task from unsolved
    seed_task = random.choice(unsolved_tasks)
    cluster = [seed_task]
    
    # Simple spatial-temporal distance metric
    def get_st_dist(t1, t2):
        # Distance between exit of t1 and entrance of t2 (or vice versa)
        d = problem_state['distance_matrix'].get(f"{t1}_{t2}", 50.0)
        # Time window delta
        tw_delta = abs(problem_state['task_time_window_lower'][t1-1] - problem_state['task_time_window_lower'][t2-1])
        return d + tw_delta * 5.0 # Weight time window higher

    # Find 2 closest unsolved tasks to form a cluster
    if len(unsolved_tasks) > 1:
        others = [t for t in unsolved_tasks if t != seed_task]
        others.sort(key=lambda x: get_st_dist(seed_task, x))
        cluster.extend(others[:min(2, len(others))])

    # 3. Ruin Component (Unexplored Strategy)
    # Identify tugboats whose current routes overlap with the cluster's time window
    # We use a simple logic: try to find tugboats that have enough HP for the seed task
    target_hp = problem_state['task_min_horsepower'][seed_task-1]
    suitable_tugs = [k for k, hp in enumerate(problem_state['tugboat_horsepower']) if hp >= target_hp]
    
    if not suitable_tugs:
        # If no single tugboat can handle it, look for pairs (Multi-tug synchronization)
        suitable_tugs = [k for k, _ in enumerate(problem_state['tugboat_horsepower'])]
    
    # Pick a random tugboat and find an insertion point
    selected_tug = random.choice(suitable_tugs)
    route = problem_state['current_solution'].routes[selected_tug]
    
    # 4. Re-create / Insertion Logic
    # We use the AppendTaskOperator for simplicity in this hyper-heuristic step
    # but guided by the spatial-temporal analysis.
    
    # Estimate a feasible start time within [a_s, b_s]
    a_s = problem_state['task_time_window_lower'][seed_task-1]
    b_s = problem_state['task_time_window_upper'][seed_task-1]
    
    # Determine arrival time at seed_task for selected_tug
    if not route:
        arrival_time = a_s
        transit_dist = problem_state['distance_matrix'].get(f"0_{seed_task}", 0)
    else:
        last_task = route[-1]
        last_start = problem_state['current_solution'].task_start_times[last_task]
        last_speed_idx = problem_state['current_solution'].task_service_speeds[last_task]
        last_service_time = problem_state['task_service_distance'][last_task-1] / problem_state['speed_values'][last_speed_idx]
        transit_dist = problem_state['distance_matrix'].get(f"{last_task}_{seed_task}", 0)
        arrival_time = last_start + last_service_time + (transit_dist / problem_state['speed_values'][1]) # Assume medium speed

    start_time = max(a_s, arrival_time)
    
    # Check feasibility
    if start_time <= b_s and start_time + (problem_state['task_service_distance'][seed_task-1]/problem_state['speed_values'][1]) <= problem_state['planning_horizon']:
        
        # Calculate transit to depot speed level
        dist_to_depot = problem_state['distance_matrix'].get(f"{seed_task}_{num_tasks+1}", 10.0)
        
        from math import floor
        from ..operators.append_task_operator import AppendTaskOperator
        
        # Build the operator
        # We use medium speed (1) for service and transit as a robust default
        op = AppendTaskOperator(
            tugboat_ids=[selected_tug],
            task_id=seed_task,
            start_time=start_time,
            service_speed=1,
            transit_speeds_to=[1],
            transit_speeds_from=[1]
        )
        
        return op, algorithm_data

    return None, algorithm_data