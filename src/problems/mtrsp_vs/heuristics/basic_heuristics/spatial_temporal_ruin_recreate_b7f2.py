import random
import math
from typing import List, Dict, Tuple, Union, Optional

def spatial_temporal_ruin_recreate_b7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate (Destroy & Repair) heuristic.
    Strategy: 
    1. Destroy: Randomly removes a cluster of tasks based on spatial-temporal proximity.
    2. Repair: Re-inserts tasks using a savings-influenced greedy logic with speed adjustment.
    """
    
    # 1. Initialize or retrieve algorithm state
    if 'destroyed_tasks' not in algorithm_data:
        algorithm_data['destroyed_tasks'] = []
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    dist_matrix = problem_state['distance_matrix']
    
    # Identify currently solved tasks
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    # --- RUIN PHASE ---
    # If we have solved tasks, remove a cluster (15-30% of tasks)
    tasks_to_remove = []
    if len(solved_tasks) > 0:
        ruin_size = max(1, int(len(solved_tasks) * 0.2))
        seed_task = random.choice(solved_tasks)
        
        # Calculate "relatedness" (distance + time window overlap)
        relatedness = []
        for t in solved_tasks:
            d_key = f"{seed_task}_{t}" if f"{seed_task}_{t}" in dist_matrix else f"{t}_{seed_task}"
            dist = dist_matrix.get(d_key, 50.0)
            time_diff = abs(problem_state['task_time_window_lower'][seed_task-1] - problem_state['task_time_window_lower'][t-1])
            score = dist + (time_diff * 5.0) # Weight time vs space
            relatedness.append((t, score))
        
        relatedness.sort(key=lambda x: x[1])
        tasks_to_remove = [t for t, score in relatedness[:ruin_size]]

    # --- REPAIR PHASE ---
    # We focus on one task from the unassigned pool or just destroyed pool
    unassigned = [t for t in range(1, num_tasks + 1) if t not in solved_tasks or t in tasks_to_remove]
    
    if not unassigned:
        return None, algorithm_data # No moves possible

    target_task = random.choice(unassigned)
    target_idx = target_task - 1
    
    # Parameters for the target task
    min_hp = problem_state['task_min_horsepower'][target_idx]
    max_tugs = problem_state['task_max_tugs'][target_idx]
    tw_a = problem_state['task_time_window_lower'][target_idx]
    tw_b = problem_state['task_time_window_upper'][target_idx]
    
    # Try to find a set of tugboats that can satisfy HP demand
    # Sort tugboats by 'efficiency' (HP / beta)
    tug_indices = list(range(problem_state['num_tugboats']))
    tug_indices.sort(key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)
    
    selected_tugs = []
    current_hp = 0.0
    for k in tug_indices:
        if len(selected_tugs) < max_tugs:
            selected_tugs.append(k)
            current_hp += problem_state['tugboat_horsepower'][k]
            if current_hp >= min_hp:
                break
    
    if current_hp < min_hp:
        return None, algorithm_data

    # Find best insertion point (Append logic for simplicity in this iteration)
    # Check if tugboats can reach the task within time window
    earliest_possible = tw_a
    for k in selected_tugs:
        route = current_sol.routes[k]
        last_node = route[-1] if route else 0
        dist_to = dist_matrix.get(f"{last_node}_{target_task}", 100.0)
        
        # Calculate arrival time from last node at medium speed (index 1)
        prev_finish_time = 0.0
        if route:
            prev_task = route[-1]
            prev_finish_time = current_sol.task_start_times[prev_task] + \
                               (problem_state['task_service_distance'][prev_task-1] / problem_state['speed_values'][current_sol.task_service_speeds[prev_task]])
        
        travel_time = dist_to / problem_state['speed_values'][1]
        earliest_possible = max(earliest_possible, prev_finish_time + travel_time)

    # If within window
    if earliest_possible <= tw_b:
        # Create the Append Operator
        # We choose medium speed (1) for service and transit as a balance
        try:
            op = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=target_task,
                start_time=earliest_possible,
                service_speed=1,
                transit_speeds_to=1,
                transit_speeds_from=1
            )
            return op, algorithm_data
        except:
            return None, algorithm_data

    return None, algorithm_data

class BaseOperator:
    def run(self, solution):
        pass

class AppendTaskOperator(BaseOperator):
    def __init__(self, tugboat_ids, task_id, start_time, service_speed, transit_speeds_to, transit_speeds_from=None):
        self.tugboat_ids = [tugboat_ids] if isinstance(tugboat_ids, int) else sorted(tugboat_ids)
        self.task_id = task_id
        self.start_time = start_time
        self.service_speed = service_speed
        self.transit_speeds_to = [transit_speeds_to] * len(self.tugboat_ids) if isinstance(transit_speeds_to, int) else list(transit_speeds_to)
        self.transit_speeds_from = [1] * len(self.tugboat_ids) if transit_speeds_from is None else ([transit_speeds_from] * len(self.tugboat_ids) if isinstance(transit_speeds_from, int) else list(transit_speeds_from))

    def run(self, solution):
        # The actual logic is handled by the framework's Solution class via the operator
        return solution