import random
from typing import List, Dict, Union, Tuple

def ruin_and_recreate_lns_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate strategy using a Large Neighborhood Search logic.
    Focuses on removing 'expensive' or 'poorly fit' tasks and re-inserting them 
    using a multi-base aware regret logic.
    """
    
    # 1. Extract Problem Data
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    
    # 2. Identify Tasks to Ruin (Remove)
    # If the solution is empty, we act as a constructive heuristic
    completed_tasks = list(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    # Selection logic: If we have completed tasks, remove a portion of them (e.g., 20%)
    # based on a distance-based "outlier" score or just random for diversity.
    tasks_to_remove = []
    if len(completed_tasks) > 5:
        ruin_count = max(1, int(len(completed_tasks) * 0.2))
        tasks_to_remove = random.sample(completed_tasks, ruin_count)
    
    # The tasks available for "recreate" are the previously uncompleted + ruined ones
    pool = list(set(uncompleted_tasks) | set(tasks_to_remove))
    random.shuffle(pool) # Diversity in selection order
    
    # 3. Recreate Logic (Regret-like Insertion)
    # We look for a task in the pool that can be inserted with minimum cost
    best_op = None
    min_insertion_cost = float('inf')
    
    for task_id in pool:
        required_hp = task_min_hp[task_id - 1]
        max_tugs = task_max_tugs[task_id - 1]
        
        # Find feasible tugboats for this task
        feasible_tugs = []
        for k in range(num_tugboats):
            # Check fuel/time feasibility for tugboat k to append this task
            route = current_sol.routes[k]
            base_idx = tugboat_base_assignment[k]
            
            # Get last node
            last_node = route[-1] if route else base_idx
            travel_key = f"{last_node}_{task_id}"
            
            if travel_key in time_matrix:
                travel_time = time_matrix[travel_key]
                arrival_time = 0.0
                if route:
                    arrival_time = current_sol.task_start_times[route[-1]] + problem_state['task_service_time'][route[-1]-1]
                
                earliest_start = max(problem_state['task_time_window_lower'][task_id-1], arrival_time + travel_time)
                
                if earliest_start <= problem_state['task_time_window_upper'][task_id-1]:
                    # Check return to base feasibility
                    return_key = f"{task_id}_{num_tasks + abs(base_idx)}"
                    if return_key in time_matrix:
                        total_time = earliest_start + problem_state['task_service_time'][task_id-1] + time_matrix[return_key]
                        if total_time <= problem_state['planning_horizon']:
                            feasible_tugs.append((k, earliest_start, travel_time))
        
        # Try to form a coalition of tugboats to satisfy HP
        feasible_tugs.sort(key=lambda x: x[1]) # Sort by earliest arrival
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for k_id, start_t, travel_t in feasible_tugs:
            selected_tugs.append(k_id)
            current_hp += tug_hp[k_id]
            latest_arrival = max(latest_arrival, start_t)
            
            if current_hp >= required_hp:
                break
        
        if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
            # Calculate cost: fuel (approx by travel time * HP)
            cost = sum(tug_hp[tid] * problem_state['tugboat_beta'][tid] for tid in selected_tugs) * latest_arrival
            
            if cost < min_insertion_cost:
                min_insertion_cost = cost
                best_op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=latest_arrival)

    # 4. Fallback: If no insertion found, return a dummy or random move
    if best_op is None:
        # If we ruined something and can't put it back, we just return the current state
        # In a hyper-heuristic, we must return an operator. 
        # Here we try to pick any uncompleted task and a random tugboat as a last resort.
        for t_id in pool:
            best_op = AppendTaskOperator(tugboat_ids=[0], task_id=t_id, start_time=problem_state['task_time_window_lower'][t_id-1])
            break

    return best_op, algorithm_data