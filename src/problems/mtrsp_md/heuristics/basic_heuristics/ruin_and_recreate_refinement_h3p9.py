import random
import math
from typing import List, Dict, Union, Tuple

def ruin_and_recreate_refinement_h3p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Ruin and Recreate heuristic that removes a cluster of geographically/temporally 
    related tasks and re-inserts them to optimize fuel consumption and completion rate.
    Uses 'ruin_and_recreate_meta_logic' from the unexplored strategy list.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    
    # 1. Ruin Phase: Selection of tasks to remove
    # If solution is empty, we act as a constructive greedy to start
    completed_tasks = list(current_sol.task_start_times.keys())
    
    if not completed_tasks or len(completed_tasks) < 2:
        # Fallback: Find an uncompleted task to try and insert
        all_tasks = set(range(1, num_tasks + 1))
        uncompleted = list(all_tasks - set(completed_tasks))
        if not uncompleted:
            return None, algorithm_data
        
        target_task = random.choice(uncompleted)
        return _find_best_insertion(target_task, current_sol, problem_state, algorithm_data)

    # Ruin: Randomly pick a seed task and find its nearest neighbors in time/space
    seed_task = random.choice(completed_tasks)
    ruin_size = min(len(completed_tasks), random.randint(2, 5))
    
    # Calculate relatedness (distance + time difference)
    relatedness = []
    for t_id in completed_tasks:
        if t_id == seed_task: continue
        
        # Space distance
        dist_key = f"{seed_task}_{t_id}"
        dist = time_matrix.get(dist_key, time_matrix.get(f"{t_id}_{seed_task}", 10.0))
        
        # Time distance
        time_diff = abs(current_sol.task_start_times[seed_task] - current_sol.task_start_times[t_id])
        
        score = dist + time_diff
        relatedness.append((t_id, score))
    
    relatedness.sort(key=lambda x: x[1])
    tasks_to_ruin = [seed_task] + [x[0] for x in relatedness[:ruin_size-1]]
    
    # 2. Generate a "ruined" solution (internal representation)
    # This involves removing tasks from routes and task_tugboats
    new_routes = [route[:] for route in current_sol.routes]
    new_task_tugboats = {tid: tugs[:] for tid, tugs in current_sol.task_tugboats.items() if tid not in tasks_to_ruin}
    new_task_start_times = {tid: val for tid, val in current_sol.task_start_times.items() if tid not in tasks_to_ruin}
    
    for r_idx in range(len(new_routes)):
        new_routes[r_idx] = [tid for tid in new_routes[r_idx] if tid not in tasks_to_ruin]
    
    ruined_sol = Solution(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        tugboat_base_assignment=current_sol.tugboat_base_assignment,
        num_tasks=num_tasks,
        num_bases=problem_state['num_bases']
    )
    
    # 3. Recreate Phase: Re-insert ruined tasks (greedy with multi-tugboat support)
    # We pick the first ruined task and try to find its best position
    target_task = tasks_to_ruin[0]
    return _find_best_insertion(target_task, ruined_sol, problem_state, algorithm_data)

def _find_best_insertion(task_id: int, sol: Solution, problem_state: dict, algorithm_data: dict) -> tuple:
    """Helper to find the best Insertion/Append operator for a specific task."""
    
    best_op = None
    min_fuel_increase = float('inf')
    
    num_tugs = problem_state['num_tugboats']
    hp_req = problem_state['task_min_horsepower'][task_id-1]
    max_tugs_req = problem_state['task_max_tugs'][task_id-1]
    
    # Simple Coalition Building: Pick the most powerful tugboats available
    # to meet HP requirement with minimum number of vessels
    available_tugs = []
    for k in range(num_tugs):
        # Check if tugboat belongs to a base with capacity (simplified check)
        available_tugs.append(k)
    
    available_tugs.sort(key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)
    
    selected_tugs = []
    current_hp = 0.0
    for k in available_tugs:
        selected_tugs.append(k)
        current_hp += problem_state['tugboat_horsepower'][k]
        if current_hp >= hp_req or len(selected_tugs) >= max_tugs_req:
            break
            
    if current_hp < hp_req:
        return None, algorithm_data

    # Try Appending to the end of selected tugboats' routes
    earliest_start = problem_state['task_time_window_lower'][task_id-1]
    latest_start = problem_state['task_time_window_upper'][task_id-1]
    
    # Calculate feasible start time based on previous tasks in routes
    ready_time = earliest_start
    for tug_id in selected_tugs:
        route = sol.routes[tug_id]
        if not route:
            # Traveling from base
            base_id = sol.tugboat_base_assignment[tug_id]
            travel_time = problem_state['time_matrix'].get(f"{base_id}_{task_id}", 1.0)
            ready_time = max(ready_time, travel_time)
        else:
            prev_task = route[-1]
            finish_time = sol.task_start_times[prev_task] + problem_state['task_service_time'][prev_task-1]
            travel_time = problem_state['time_matrix'].get(f"{prev_task}_{task_id}", 1.0)
            ready_time = max(ready_time, finish_time + travel_time)
            
    if ready_time <= latest_start:
        best_op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=ready_time)
        
    return best_op, algorithm_data