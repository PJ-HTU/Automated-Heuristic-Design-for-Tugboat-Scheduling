import math
from typing import List, Dict, Tuple, Union
from src.problems.mtrsp.components import Solution, AppendTaskOperator, InsertTaskOperator

def regret_insertion_k2_v9a1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a 2-Regret Insertion Heuristic for MTRSP.
    Prioritizes tasks based on the cost difference between the best and second-best 
    insertion options across all tugboats.
    """
    # 1. Extract necessary data
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    num_tugboats = problem_state['num_tugboats']
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper to calculate insertion cost (transit fuel + service fuel)
    def calculate_insertion_cost(task_id: int, tugboat_id: int, pos: int) -> float:
        # Check basic horsepower constraint first (Simplified for single insertion)
        if problem_state['tugboat_horsepower'][tugboat_id] < problem_state['task_min_horsepower'][task_id - 1]:
            return float('inf')
        
        route = current_sol.routes[tugboat_id]
        
        # Determine predecessor and successor nodes
        prev_node = 0 if pos == 0 else route[pos-1]
        next_node = (problem_state['num_tasks'] + 1) if pos == len(route) else route[pos]
        
        # Calculate travel times
        time_matrix = problem_state['time_matrix']
        t_prev_curr = time_matrix.get(f"{prev_node}_{task_id}", float('inf'))
        t_curr_next = time_matrix.get(f"{task_id}_{next_node}", float('inf'))
        t_prev_next = time_matrix.get(f"{prev_node}_{next_node}", 0.0) if prev_node != 0 or next_node != (problem_state['num_tasks'] + 1) else 0.0

        if t_prev_curr == float('inf') or t_curr_next == float('inf'):
            return float('inf')

        # Time Window and Propagation check
        # Get start time of previous task
        if prev_node == 0:
            arrival_time = t_prev_curr
        else:
            prev_start = current_sol.task_start_times[prev_node]
            arrival_time = prev_start + problem_state['task_service_time'][prev_node-1] + t_prev_curr
            
        start_time = max(arrival_time, problem_state['task_time_window_lower'][task_id-1])
        
        # Feasibility checks
        if start_time > problem_state['task_time_window_upper'][task_id-1]:
            return float('inf')
        
        # Check if following tasks still feasible (Simplified check)
        if next_node != (problem_state['num_tasks'] + 1):
            next_arrival = start_time + problem_state['task_service_time'][task_id-1] + t_curr_next
            if next_arrival > problem_state['task_time_window_upper'][next_node-1]:
                return float('inf')

        # Fuel check (approximate)
        hp = problem_state['tugboat_horsepower'][tugboat_id]
        beta = problem_state['tugboat_beta'][tugboat_id]
        alpha = problem_state['tugboat_alpha'][tugboat_id]
        service_fuel = alpha * hp * problem_state['task_service_time'][task_id-1]
        extra_transit_fuel = beta * hp * (t_prev_curr + t_curr_next - t_prev_next)
        
        total_additional_fuel = service_fuel + extra_transit_fuel
        current_fuel = problem_state['get_tugboat_fuel_used'](tugboat_id, current_sol)
        
        if current_fuel + total_additional_fuel > problem_state['tugboat_fuel_capacity'][tugboat_id]:
            return float('inf')

        return total_additional_fuel, start_time

    regret_scores = []

    # 2. Compute regret for each unassigned task
    for task_id in unassigned_tasks:
        insertion_options = [] # list of (cost, tugboat, pos, start_time)
        
        for k in range(num_tugboats):
            route_len = len(current_sol.routes[k])
            for pos in range(route_len + 1):
                cost, s_time = calculate_insertion_cost(task_id, k, pos)
                if cost != float('inf'):
                    insertion_options.append((cost, k, pos, s_time))
        
        if not insertion_options:
            continue
            
        insertion_options.sort(key=lambda x: x[0])
        
        # Calculate 2-regret: difference between 2nd best and 1st best cost
        best_cost = insertion_options[0][0]
        second_best_cost = insertion_options[1][0] if len(insertion_options) > 1 else best_cost + problem_state['penalty_weight']
        
        regret_value = second_best_cost - best_cost
        regret_scores.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_option': insertion_options[0]
        })

    # 3. Pick task with highest regret
    if not regret_scores:
        return None, algorithm_data

    regret_scores.sort(key=lambda x: x['regret'], reverse=True)
    target = regret_scores[0]
    best_opt = target['best_option'] # (cost, tugboat, pos, s_time)
    
    # 4. Return Operator
    # We use InsertTaskOperator if pos < route_length, otherwise Append is effectively the same but Insert handles both.
    operator = InsertTaskOperator(
        tugboat_ids=int(best_opt[1]),
        task_id=int(target['task_id']),
        positions=int(best_opt[2]),
        start_time=float(best_opt[3])
    )

    return operator, algorithm_data