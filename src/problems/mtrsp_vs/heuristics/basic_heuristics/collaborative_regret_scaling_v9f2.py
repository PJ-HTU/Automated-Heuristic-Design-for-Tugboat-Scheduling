import math
from typing import List, Dict, Tuple, Union, Optional

def collaborative_regret_scaling_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #6.
    Focuses on high-regret tasks and optimizes multi-tugboat collaborative assignments
    using a look-ahead regret mechanism and speed-fuel trade-off balancing.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    current_sol = problem_state['current_solution']
    
    # Identify unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    def get_travel_time(dist, speed_idx):
        return dist / speed_values[speed_idx]

    def calculate_insertion_cost(task_id, tug_id, sol):
        """Calculates the best insertion point at the end of a route for a tug."""
        route = sol.routes[tug_id]
        prev_node = route[-1] if route else -1
        
        # Distance from last node to task entrance
        key_to = f"0_{task_id}" if prev_node == -1 else f"{prev_node}_{task_id}"
        d_to = dist_matrix.get(key_to, 1e6)
        
        best_cost = float('inf')
        best_params = None
        
        # Try all transit speeds to get there
        for v_to in range(len(speed_values)):
            t_to = get_travel_time(d_to, v_to)
            
            # Earliest possible arrival
            if prev_node == -1:
                arrival_time = t_to
            else:
                prev_task_id = prev_node
                prev_start = sol.task_start_times[prev_task_id]
                prev_speed = sol.task_service_speeds[prev_task_id]
                prev_service_time = get_travel_time(task_dist[prev_task_id-1], prev_speed)
                arrival_time = prev_start + prev_service_time + t_to
            
            # Check time window
            actual_start = max(arrival_time, task_tw_l[task_id-1])
            if actual_start > task_tw_u[task_id-1]:
                continue
                
            # Try all service speeds
            for v_ser in range(len(speed_values)):
                t_ser = get_travel_time(task_dist[task_id-1], v_ser)
                if actual_start + t_ser > problem_state['planning_horizon']:
                    continue
                
                # Fuel calculation (simplified heuristic cost)
                # Cost = transit fuel + service fuel
                cost = (d_to * (speed_values[v_to]**2)) + (task_dist[task_id-1] * (speed_values[v_ser]**2))
                
                if cost < best_cost:
                    best_cost = cost
                    best_params = {
                        'start_time': actual_start,
                        'service_speed': v_ser,
                        'transit_speed_to': v_to
                    }
        return best_cost, best_params

    # 2. Regret Analysis
    task_insertion_options = []
    for t_id in unsolved_tasks:
        tug_costs = []
        for k in range(num_tugs):
            cost, params = calculate_insertion_cost(t_id, k, current_sol)
            if params:
                tug_costs.append((cost, k, params))
        
        if not tug_costs:
            continue
            
        tug_costs.sort(key=lambda x: x[0])
        
        # Determine how many tugs needed to satisfy HP
        needed_hp = task_min_hp[t_id-1]
        selected_tugs = []
        cum_hp = 0
        total_cost = 0
        
        for cost, k, params in tug_costs:
            selected_tugs.append((k, params))
            cum_hp += tug_hp[k]
            total_cost += cost
            if cum_hp >= needed_hp and len(selected_tugs) <= task_max_tugs[t_id-1]:
                break
        
        if cum_hp >= needed_hp:
            # Calculate regret (difference to second best tug combination)
            # For simplicity in this heuristic, we use the cost of the first valid group
            regret = total_cost 
            task_insertion_options.append({
                'task_id': t_id,
                'tugs': [x[0] for x in selected_tugs],
                'params': selected_tugs[0][1], # Use timing from first tug
                'regret': regret,
                'transit_speeds_to': [x[1]['transit_speed_to'] for x in selected_tugs]
            })

    if not task_insertion_options:
        return None, algorithm_data

    # Sort by "Regret" - here prioritized by earliest deadline tasks that are feasible
    task_insertion_options.sort(key=lambda x: (task_tw_u[x['task_id']-1], -x['regret']))
    
    best_pick = task_insertion_options[0]
    
    # 3. Construct Operator
    from __main__ import AppendTaskOperator
    
    operator = AppendTaskOperator(
        tugboat_ids=best_pick['tugs'],
        task_id=best_pick['task_id'],
        start_time=best_pick['params']['start_time'],
        service_speed=best_pick['params']['service_speed'],
        transit_speeds_to=best_pick['transit_speeds_to'],
        transit_speeds_from=1 # Default to medium
    )
    
    return operator, algorithm_data