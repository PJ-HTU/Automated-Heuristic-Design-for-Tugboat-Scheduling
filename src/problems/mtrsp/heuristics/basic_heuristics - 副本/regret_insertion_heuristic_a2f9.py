import math
from typing import Tuple, List, Dict, Union
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def regret_insertion_heuristic_a2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-based Insertion Heuristic (Regret-2).
    Strategy: For each unassigned task, find the best and second-best insertion 
    positions across all tugboats. Select the task where the difference (regret) 
    is largest to avoid missing critical scheduling windows.
    """
    
    # 1. Extract problem state and helper functions
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    hp_list = problem_state['tugboat_horsepower']
    min_hp_req = problem_state['task_min_horsepower']
    max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    duration = problem_state['task_service_time']
    time_matrix = problem_state['time_matrix']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']

    task_regrets = []

    # 2. For each unassigned task, calculate the cost of the two best insertions
    for task_id in unassigned_tasks:
        idx = task_id - 1
        required_hp = min_hp_req[idx]
        limit_tugs = max_tugs[idx]
        
        insertion_options = []

        # Simplify: Look for the best tugboat or best group of tugboats
        # To keep it efficient, we evaluate single-tugboat or dual-tugboat combinations
        # that satisfy the HP requirement and time windows.
        
        for k in range(num_tugboats):
            # Check if single tugboat k can do it
            if hp_list[k] >= required_hp:
                route = current_sol.routes[k]
                for pos in range(len(route) + 1):
                    # Calculate cost and feasibility
                    cost, start_t = evaluate_insertion_cost(
                        k, task_id, pos, current_sol, problem_state
                    )
                    if cost < float('inf'):
                        insertion_options.append((cost, k, pos, start_t))
        
        # Sort options by cost
        insertion_options.sort(key=lambda x: x[0])
        
        if not insertion_options:
            continue
            
        best_cost = insertion_options[0][0]
        second_best_cost = insertion_options[1][0] if len(insertion_options) > 1 else best_cost + 5000
        
        regret_value = second_best_cost - best_cost
        task_regrets.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_config': insertion_options[0]
        })

    if not task_regrets:
        return None, algorithm_data

    # 3. Select task with maximum regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    best_task = task_regrets[0]
    
    cost, tug_id, pos, start_time = best_task['best_config']
    
    # 4. Return the InsertTaskOperator
    operator = InsertTaskOperator(
        tugboat_ids=int(tug_id),
        task_id=int(best_task['task_id']),
        positions=int(pos),
        start_time=float(start_time)
    )
    
    return operator, algorithm_data

def evaluate_insertion_cost(tug_id, task_id, pos, solution, state) -> tuple:
    """Calculates additional fuel cost and checks feasibility for insertion."""
    route = solution.routes[tug_id]
    idx = task_id - 1
    
    # Simple temporal feasibility check
    # Get previous node and next node
    prev_node = route[pos-1] if pos > 0 else 0
    next_node = route[pos] if pos < len(route) else state['num_tasks'] + 1
    
    # Est. Arrival Time
    if prev_node == 0:
        arrival_time = state['time_matrix'].get(f"0_{task_id}", 0)
    else:
        prev_start = solution.task_start_times[prev_node]
        prev_end = prev_start + state['task_service_time'][prev_node-1]
        travel = state['time_matrix'].get(f"{prev_node}_{task_id}", 999)
        arrival_time = prev_end + travel
        
    start_time = max(arrival_time, state['task_time_window_lower'][idx])
    
    # Constraint: Time Window
    if start_time > state['task_time_window_upper'][idx]:
        return float('inf'), 0
    
    # Constraint: Next node feasibility
    finish_time = start_time + state['task_service_time'][idx]
    if next_node <= state['num_tasks']:
        travel_to_next = state['time_matrix'].get(f"{task_id}_{next_node}", 999)
        if finish_time + travel_to_next > solution.task_start_times[next_node]:
            return float('inf'), 0
    elif finish_time + state['time_matrix'].get(f"{task_id}_{next_node}", 0) > state['planning_horizon']:
        return float('inf'), 0

    # Calculate Marginal Fuel Cost
    hp = state['tugboat_horsepower'][tug_id]
    # Service fuel
    service_fuel = state['tugboat_alpha'][tug_id] * hp * state['task_service_time'][idx]
    # Transit change: (prev->task + task->next) - (prev->next)
    t1 = state['time_matrix'].get(f"{prev_node}_{task_id}", 0)
    t2 = state['time_matrix'].get(f"{task_id}_{next_node}", 0)
    t_old = state['time_matrix'].get(f"{prev_node}_{next_node}", 0)
    transit_fuel = state['tugboat_beta'][tug_id] * hp * (t1 + t2 - t_old)
    
    total_marginal_cost = service_fuel + transit_fuel
    
    return total_marginal_cost, start_time