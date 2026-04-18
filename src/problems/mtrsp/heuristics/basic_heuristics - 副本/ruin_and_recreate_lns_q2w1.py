import random
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def ruin_and_recreate_lns_q2w1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Large Neighborhood Search (LNS) Ruin-and-Recreate heuristic.
    Strategy: Randomly removes a percentage of assigned tasks and re-inserts tasks 
    using a greedy feasibility-first approach.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    task_tugboats = current_sol.task_tugboats
    
    # --- RUIN PHASE ---
    # If we have assigned tasks, remove some to create a "hole" in the solution
    assigned_tasks = list(task_tugboats.keys())
    
    if assigned_tasks and random.random() < 0.8:
        # Removal intensity: 10% to 30% of assigned tasks
        removal_count = max(1, int(len(assigned_tasks) * random.uniform(0.1, 0.3)))
        tasks_to_remove = random.sample(assigned_tasks, removal_count)
        
        # Reconstruct solution without these tasks
        new_routes = []
        for route in current_sol.routes:
            new_routes.append([t for t in route if t not in tasks_to_remove])
        
        new_task_tugboats = {t: tugs[:] for t, tugs in task_tugboats.items() if t not in tasks_to_remove}
        new_task_start_times = {t: time for t, time in current_sol.task_start_times.items() if t not in tasks_to_remove}
        
        working_sol = Solution(new_routes, new_task_tugboats, new_task_start_times, num_tasks)
    else:
        working_sol = current_sol

    # --- RECREATE PHASE ---
    # Get all unassigned tasks (including those just ruined)
    unassigned = problem_state['get_unassigned_tasks'](working_sol)
    if not unassigned:
        # If no tasks to insert, return a dummy or a small shift (no-op)
        return None, algorithm_data

    random.shuffle(unassigned)
    
    # Try to find a feasible insertion for an unassigned task
    for task_id in unassigned:
        idx = task_id - 1
        req_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]
        
        # Identify candidate tugboats and their feasible insertion points
        candidates = []
        for k in range(problem_state['num_tugboats']):
            route = working_sol.routes[k]
            # Try every position in the route
            for pos in range(len(route) + 1):
                # Calculate earliest arrival at this position
                if pos == 0:
                    prev_loc = 0
                    prev_time = 0.0
                else:
                    prev_task = route[pos-1]
                    prev_loc = prev_task
                    prev_time = working_sol.task_start_times[prev_task] + problem_state['task_service_time'][prev_task-1]
                
                travel_key = f"{prev_loc}_{task_id}"
                arrival_time = prev_time + problem_state['time_matrix'].get(travel_key, 0.0)
                ready_time = max(arrival_time, a_s)
                
                # Check time window and planning horizon
                if ready_time <= b_s and (ready_time + duration) <= problem_state['planning_horizon']:
                    # Check return to depot feasibility (rough check)
                    next_loc = task_id
                    dest_node = num_tasks + 1
                    return_key = f"{next_loc}_{dest_node}"
                    if (ready_time + duration + problem_state['time_matrix'].get(return_key, 0.0)) <= problem_state['planning_horizon']:
                        candidates.append({
                            'k': k, 
                            'pos': pos, 
                            'time': ready_time, 
                            'hp': problem_state['tugboat_horsepower'][k]
                        })
        
        if not candidates:
            continue

        # Sort candidates by time and HP to pick the "best" subset for collaborative tasks
        candidates.sort(key=lambda x: (x['time'], -x['hp']))
        
        # Group candidates by similar start times to allow collaboration
        # For simplicity in this heuristic, we pick a set of tugboats that can all start by a certain time
        for i in range(len(candidates)):
            selected_cands = [candidates[i]]
            current_hp = candidates[i]['hp']
            start_time = candidates[i]['time']
            
            # Try to add more tugboats to meet HP requirement
            for j in range(i + 1, len(candidates)):
                if len(selected_cands) >= max_tugs or current_hp >= req_hp:
                    break
                # Must be able to start at the same synchronized time
                if candidates[j]['k'] not in [c['k'] for c in selected_cands]:
                    sync_time = max(start_time, candidates[j]['time'])
                    if sync_time <= b_s:
                        selected_cands.append(candidates[j])
                        current_hp += candidates[j]['hp']
                        start_time = sync_time
            
            if current_hp >= req_hp:
                # Target found! Construct Operator
                t_ids = [c['k'] for c in selected_cands]
                positions = [c['pos'] for c in selected_cands]
                
                op = InsertTaskOperator(
                    tugboat_ids=t_ids,
                    task_id=task_id,
                    positions=positions,
                    start_time=start_time
                )
                return op, algorithm_data

    return None, algorithm_data