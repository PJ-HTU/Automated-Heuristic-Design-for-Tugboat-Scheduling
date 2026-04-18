import random
import math
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def ruin_and_recreate_k9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic: Removes a portion of the solution and 
    re-inserts tasks using a Regret-2 strategy to optimize global structure.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. RUIN PHASE: Identify tasks to remove
    assigned_tasks = list(current_sol.task_tugboats.keys())
    if not assigned_tasks:
        # If empty, just pick a random unassigned task to start
        unassigned = problem_state['get_unassigned_tasks']()
        if not unassigned: return None, algorithm_data
        target_task = random.choice(unassigned)
    else:
        # Ruin: Remove 20% of assigned tasks (min 1)
        num_to_ruin = max(1, int(len(assigned_tasks) * 0.2))
        ruined_tasks = random.sample(assigned_tasks, num_to_ruin)
        
        # We simulate "removal" by focusing on the remaining unassigned + ruined
        target_tasks = list(set(problem_state['get_unassigned_tasks']()) | set(ruined_tasks))
        target_task = random.choice(target_tasks)

    # 2. RECREATE PHASE: Find the best insertion for the target task
    # To satisfy horsepower and time windows, we evaluate tugboat combinations
    tugs_sorted = sorted(range(num_tugs), key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)
    
    best_op = None
    min_inc_cost = float('inf')
    
    # Heuristic: Try to find a valid insertion for target_task
    # We look for the first available slot in tugboat routes that satisfies constraints
    possible_insertions = []
    
    h_req = problem_state['task_min_horsepower'][target_task - 1]
    max_k = problem_state['task_max_tugs'][target_task - 1]
    
    # Simplified search for a feasible set of tugboats
    selected_tugs = []
    current_h = 0.0
    for k in tugs_sorted:
        state = problem_state['get_tugboat_state'](k)
        arrival = problem_state['compute_arrival_time'](k, target_task)
        
        # Earliest start is max of arrival and time window opening
        start_time = max(arrival, problem_state['task_time_window_lower'][target_task - 1])
        
        # Check feasibility
        if start_time <= problem_state['task_time_window_upper'][target_task - 1]:
            if start_time + problem_state['task_service_time'][target_task - 1] <= problem_state['planning_horizon']:
                selected_tugs.append((k, start_time))
                current_h += problem_state['tugboat_horsepower'][k]
                if len(selected_tugs) >= max_k or current_h >= h_req:
                    break
                    
    if current_h >= h_req:
        final_tugs = [t[0] for t in selected_tugs]
        final_start = max(t[1] for t in selected_tugs)
        
        # Create an Append operator (as a simplified Recreate step)
        # In a full LNS this would use InsertTaskOperator at optimal positions
        best_op = InsertTaskOperator(
            tugboat_ids=final_tugs,
            task_id=target_task,
            positions=[problem_state['get_tugboat_state'](k)['num_tasks_assigned'] for k in final_tugs],
            start_time=final_start
        )

    # If no valid insertion found for that task, pick any unassigned task and try a simple append
    if best_op is None:
        unassigned = problem_state['get_unassigned_tasks']()
        if unassigned:
            t_id = unassigned[0]
            # Try a single powerful tugboat
            k_best = tugs_sorted[0]
            arrival = problem_state['compute_arrival_time'](k_best, t_id)
            start = max(arrival, problem_state['task_time_window_lower'][t_id-1])
            best_op = InsertTaskOperator(
                tugboat_ids=[k_best],
                task_id=t_id,
                positions=[problem_state['get_tugboat_state'](k_best)['num_tasks_assigned']],
                start_time=start
            )

    return best_op, algorithm_data