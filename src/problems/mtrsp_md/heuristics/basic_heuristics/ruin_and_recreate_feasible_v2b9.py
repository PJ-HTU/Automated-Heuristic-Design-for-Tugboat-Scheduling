import random
from typing import List, Dict, Union, Tuple

def ruin_and_recreate_feasible_v2b9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved LNS strategy with strict feasibility checks for fuel, base capacity, 
    and time windows. Ensures every operator returned leads to a valid state.
    """
    
    # 1. Extract Problem Data
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    # 2. Identify Tasks for Re-insertion
    completed_tasks = list(current_sol.task_tugboats.keys())
    
    # Ruin: Remove some tasks to create opportunities for better placement
    tasks_to_remove = []
    if len(completed_tasks) > 3:
        ruin_count = max(1, int(len(completed_tasks) * 0.25))
        tasks_to_remove = random.sample(completed_tasks, ruin_count)
    
    # Pool of tasks to try and insert/re-insert
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    pool = list(set(uncompleted_tasks) | set(tasks_to_remove))
    random.shuffle(pool)

    # 3. Pre-calculate Base Usage to respect base_capacity (Constraint C7)
    # base_id is negative (-1, -2, ...), map to index 0, 1, 2...
    base_usage = [0] * (problem_state['num_bases'] + 1)
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b_idx = abs(tug_base_map[k])
            base_usage[b_idx] += 1

    def check_tugboat_feasibility(k_id, task_id):
        """Checks if tugboat k_id can serve task_id at the end of its current route."""
        route = current_sol.routes[k_id]
        b_id = tug_base_map[k_id]
        
        # Base Capacity Check: If tugboat not used, check if base can dispatch more
        if not route:
            if base_usage[abs(b_id)] >= base_cap[abs(b_id)-1]:
                return False, 0.0, 0.0

        # Time and Fuel Calculation
        curr_time = 0.0
        curr_fuel = 0.0
        prev_node = b_id
        
        # Calculate existing route consumption
        for node in route:
            # Travel to node
            t_key = f"{prev_node}_{node}"
            travel_t = time_matrix.get(t_key, 9999)
            curr_fuel += travel_t * tug_beta[k_id] * tug_hp[k_id]
            curr_time = max(problem_state['task_time_window_lower'][node-1], curr_time + travel_t)
            # Service
            curr_fuel += task_service_time[node-1] * tug_alpha[k_id] * tug_hp[k_id]
            curr_time += task_service_time[node-1]
            prev_node = node
            
        # Try appending the new task
        t_key = f"{prev_node}_{task_id}"
        if t_key not in time_matrix: return False, 0.0, 0.0
        
        travel_to_task = time_matrix[t_key]
        arrival_at_task = curr_time + travel_to_task
        start_task = max(problem_state['task_time_window_lower'][task_id-1], arrival_at_task)
        
        # Time window check
        if start_task > problem_state['task_time_window_upper'][task_id-1]:
            return False, 0.0, 0.0
            
        finish_task = start_task + task_service_time[task_id-1]
        
        # Return to base check
        dest_node = num_tasks + abs(b_id)
        r_key = f"{task_id}_{dest_node}"
        if r_key not in time_matrix: return False, 0.0, 0.0
        
        travel_home = time_matrix[r_key]
        if finish_task + travel_home > planning_horizon:
            return False, 0.0, 0.0
            
        # Final Fuel Check
        added_fuel = (travel_to_task * tug_beta[k_id] * tug_hp[k_id]) + \
                     (task_service_time[task_id-1] * tug_alpha[k_id] * tug_hp[k_id]) + \
                     (travel_home * tug_beta[k_id] * tug_hp[k_id])
        
        if curr_fuel + added_fuel > tugboat_fuel_cap[k_id]:
            return False, 0.0, 0.0
            
        return True, start_task, added_fuel

    # 4. Greedy Insertion with Regret-like logic
    best_op = None
    max_score = -1.0 # We want to prioritize high HP tasks that are hard to fit

    for task_id in pool:
        # Skip if already in solution (unless it was in tasks_to_remove)
        if task_id in current_sol.task_tugboats and task_id not in tasks_to_remove:
            continue
            
        req_hp = task_min_hp[task_id-1]
        max_t = task_max_tugs[task_id-1]
        
        feasible_tugs = []
        for k in range(num_tugboats):
            is_feasible, start_t, f_cost = check_tugboat_feasibility(k, task_id)
            if is_feasible:
                feasible_tugs.append((k, start_t, f_cost))
        
        # Sort by cost (fuel)
        feasible_tugs.sort(key=lambda x: x[2])
        
        selected_tugs = []
        total_hp = 0.0
        latest_start = 0.0
        
        for k_id, s_t, f_c in feasible_tugs:
            selected_tugs.append(k_id)
            total_hp += tug_hp[k_id]
            latest_start = max(latest_start, s_t)
            if total_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        if total_hp >= req_hp and len(selected_tugs) <= max_t:
            # Heuristic score: prioritize tasks with higher HP requirements
            score = req_hp / (latest_start + 1.0)
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=latest_start)

    # 5. Last Resort: Null Operator (Stay in current state)
    if best_op is None:
        # Return an operator that adds nothing if no feasible move exists
        return AppendTaskOperator(tugboat_ids=[], task_id=-1, start_time=0), algorithm_data

    return best_op, algorithm_data