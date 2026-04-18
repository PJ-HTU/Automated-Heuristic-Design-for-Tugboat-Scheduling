import math
from typing import List, Dict, Tuple, Union

def collaborative_horsepower_regret_e4b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for instances with high task-to-tugboat ratios and 
    heterogeneous horsepower requirements. 
    
    Strategy:
    1. Identify unserved tasks.
    2. For each unserved task, evaluate the best and second-best insertion positions 
       across all tugboats, considering horsepower requirements (single or multi-tug).
    3. Calculate a regret value: Cost(2nd best) - Cost(Best).
    4. Select the task with the HIGHEST regret to insert next.
    5. Dynamically adjust transit speeds to satisfy time windows.
    """
    
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Get unserved tasks
    served_tasks = set()
    for route in sol.routes:
        for task_id in route:
            served_tasks.add(task_id)
    
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    best_task_to_insert = None
    best_insertion_params = None
    max_regret = -1.0

    # Hyper-parameters for evaluation
    fuel_weight = 1.0
    time_slack_weight = 10.0

    for task_id in unserved_tasks:
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs_allowed = problem_state['task_max_tugs'][idx]
        
        # Calculate insertion costs for all possible tugboat combinations
        # For specialization, we prioritize finding the best 1-tug or 2-tug combination
        insertion_options = []
        
        # Check single tugboat insertions
        for k in range(num_tugs):
            if problem_state['tugboat_horsepower'][k] >= min_hp:
                cost, params = evaluate_best_insertion(problem_state, sol, k, task_id)
                if cost < float('inf'):
                    insertion_options.append((cost, params))
        
        # If no single tug can do it, or if multi-tug is allowed, check pairs (specialized for Instance 6)
        if not insertion_options and max_tugs_allowed >= 2:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if problem_state['tugboat_horsepower'][k1] + problem_state['tugboat_horsepower'][k2] >= min_hp:
                        cost, params = evaluate_multi_insertion(problem_state, sol, [k1, k2], task_id)
                        if cost < float('inf'):
                            insertion_options.append((cost, params))

        if not insertion_options:
            continue

        # Sort by cost
        insertion_options.sort(key=lambda x: x[0])
        
        # Regret = Cost(2nd best) - Cost(Best)
        if len(insertion_options) >= 2:
            regret = insertion_options[1][0] - insertion_options[0][0]
        else:
            # High priority for tasks that only have one valid insertion point
            regret = 5000.0 + (1000.0 - insertion_options[0][0] * 0.01)

        if regret > max_regret:
            max_regret = regret
            best_task_to_insert = task_id
            best_insertion_params = insertion_options[0][1]

    if best_task_to_insert and best_insertion_params:
        from collections import namedtuple
        # Construct the InsertTaskOperator
        # Note: In our framework, InsertTaskOperator is used
        from __main__ import InsertTaskOperator
        
        return InsertTaskOperator(
            tugboat_ids=best_insertion_params['tug_ids'],
            task_id=best_task_to_insert,
            positions=best_insertion_params['positions'],
            start_time=best_insertion_params['start_time'],
            service_speed=best_insertion_params['service_speed'],
            transit_speeds_to=best_insertion_params['transit_speeds_to'],
            transit_speeds_from=best_insertion_params['transit_speeds_from']
        ), algorithm_data

    return None, algorithm_data

def evaluate_best_insertion(state, sol, tug_id, task_id) -> tuple:
    """Evaluates the best position to insert task_id into route of tug_id."""
    route = sol.routes[tug_id]
    best_cost = float('inf')
    best_params = None
    
    # Try every position
    for pos in range(len(route) + 1):
        # Determine nodes
        prev_node = route[pos-1] if pos > 0 else 0
        next_node = route[pos] if pos < len(route) else state['num_tasks'] + 1
        
        # Try different speeds (favoring medium/slow for fuel, fast for feasibility)
        for s_speed in [1, 0, 2]:
            for t_speed in [1, 2, 0]:
                # Simple feasibility check for time windows
                arrival_time = 0 # Simplified time propagation
                if pos > 0:
                    prev_task = route[pos-1]
                    arrival_time = sol.task_start_times[prev_task] + 2.0 # Estimate service + transit
                
                # Check TW
                lower = state['task_time_window_lower'][task_id-1]
                upper = state['task_time_window_upper'][task_id-1]
                start_time = max(lower, arrival_time)
                
                if start_time <= upper:
                    # Heuristic cost: fuel estimate + time window consumption
                    dist_to = state['distance_matrix'].get(f"{prev_node}_{task_id}", 10.0)
                    dist_from = state['distance_matrix'].get(f"{task_id}_{next_node}", 10.0)
                    fuel = (dist_to + dist_from) * state['speed_power_coefficients'][t_speed]
                    
                    if fuel < best_cost:
                        best_cost = fuel
                        best_params = {
                            'tug_ids': [tug_id],
                            'positions': [pos],
                            'start_time': float(start_time),
                            'service_speed': s_speed,
                            'transit_speeds_to': [t_speed],
                            'transit_speeds_from': [t_speed]
                        }
    return best_cost, best_params

def evaluate_multi_insertion(state, sol, tug_ids, task_id) -> tuple:
    """Simplified multi-tug insertion logic for regret calculation."""
    total_cost = 0
    params = {'tug_ids': tug_ids, 'positions': [], 'transit_speeds_to': [], 'transit_speeds_from': []}
    
    # Find a common start time
    latest_lower = state['task_time_window_lower'][task_id-1]
    earliest_upper = state['task_time_window_upper'][task_id-1]
    
    for tid in tug_ids:
        c, p = evaluate_best_insertion(state, sol, tid, task_id)
        if c == float('inf'): return float('inf'), None
        total_cost += c
        params['positions'].append(p['positions'][0])
        params['transit_speeds_to'].append(p['transit_speeds_to'][0])
        params['transit_speeds_from'].append(p['transit_speeds_from'][0])
        params['start_time'] = p['start_time']
        params['service_speed'] = p['service_speed']
        
    return total_cost, params