import math
from typing import List, Dict, Tuple, Union, Optional

def collaborative_regret_speed_optimizer_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #6.
    Focuses on collaborative tugboat assignments and regret-based insertion 
    with adaptive speed scaling to overcome tight time-window bottlenecks.
    """
    
    # 1. Extract problem state
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    dist_matrix = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values']
    
    # Identify unsolved tasks
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    def get_earliest_arrival(tug_id, target_task_id):
        route = sol.routes[tug_id]
        if not route:
            prev_node = "0"
            ready_time = 0.0
        else:
            prev_node = str(route[-1])
            last_task = route[-1]
            last_start = sol.task_start_times[last_task]
            last_speed = sol.task_service_speeds[last_task]
            service_time = task_dist[last_task-1] / speed_vals[last_speed]
            ready_time = last_start + service_time
        
        dist_key = f"{prev_node}_{target_task_id}"
        dist = dist_matrix.get(dist_key, 9999.0)
        
        # Try to arrive as early as possible using fast transit (speed level 2)
        transit_time = dist / speed_vals[2]
        return ready_time + transit_time

    # 2. Calculate Regret for collaborative groups
    task_regrets = []
    
    for task_id in unsolved_tasks:
        # Find all feasible tugboats for this task (considering time only)
        feasible_tugs = []
        for k in range(num_tugs):
            arr_time = get_earliest_arrival(k, task_id)
            if arr_time <= task_tw_u[task_id-1]:
                feasible_tugs.append((k, arr_time))
        
        # Sort tugs by arrival time
        feasible_tugs.sort(key=lambda x: x[1])
        
        # Check if we can satisfy HP requirements
        # We look for the best combination (greedy approach: earliest arrivals)
        possible_combos = []
        current_hp = 0
        current_tugs = []
        
        for tug_idx, arr in feasible_tugs:
            current_hp += tug_hp[tug_idx]
            current_tugs.append(tug_idx)
            if current_hp >= task_min_hp[task_id-1] and len(current_tugs) <= task_max_tugs[task_id-1]:
                # Found a valid group
                start_time = max(arr, task_tw_l[task_id-1])
                possible_combos.append({
                    'tugs': list(current_tugs),
                    'start_time': start_time,
                    'cost': start_time # Simplified cost for regret
                })
                # We only need top 2 best combos for regret
                if len(possible_combos) >= 2:
                    break
        
        if not possible_combos:
            continue
            
        regret_val = 0
        if len(possible_combos) == 1:
            regret_val = 500.0 # High priority for tasks with only one option
        else:
            regret_val = possible_combos[1]['cost'] - possible_combos[0]['cost']
            
        task_regrets.append((task_id, regret_val, possible_combos[0]))

    if not task_regrets:
        return None, algorithm_data

    # Sort by regret descending
    task_regrets.sort(key=lambda x: x[1], reverse=True)
    best_task = task_regrets[0]
    
    task_id = best_task[0]
    combo = best_task[2]
    
    # 3. Determine transit speeds
    # For Instance #6, we use 'Fast' (2) for 'To' to ensure feasibility, 
    # and 'Medium' (1) for 'From' to save fuel unless it's the last task.
    transit_speeds_to = [2] * len(combo['tugs'])
    transit_speeds_from = [1] * len(combo['tugs'])
    
    # 4. Create Operator
    from logic_operator import AppendTaskOperator
    
    op = AppendTaskOperator(
        tugboat_ids=combo['tugs'],
        task_id=task_id,
        start_time=combo['start_time'],
        service_speed=1, # Medium service speed balance
        transit_speeds_to=transit_speeds_to,
        transit_speeds_from=transit_speeds_from
    )
    
    return op, algorithm_data