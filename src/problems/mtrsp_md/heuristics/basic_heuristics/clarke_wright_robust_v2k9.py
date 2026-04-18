import math

def clarke_wright_robust_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An enhanced Clarke-Wright Savings heuristic with rigorous feasibility checks.
    Ensures HP requirements, fuel capacity, base capacity, and return-to-base timing.
    """
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    tug_base_map = problem_state['tugboat_base_assignment']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    base_cap = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Helper: Calculate fuel for a specific tugboat and route segment
    def get_fuel_usage(tug_id, dist_time, is_service=False):
        rate = problem_state['tugboat_alpha'][tug_id] if is_service else problem_state['tugboat_beta'][tug_id]
        return rate * tug_hp[tug_id] * dist_time

    # Helper: Check if a tugboat can reach task and return to base within constraints
    def check_feasibility(tug_id, task_id, start_time):
        base_id = tug_base_map[tug_id]
        dest_node = num_tasks + abs(base_id)
        
        # Service duration
        serv_dur = problem_state['task_service_time'][task_id-1]
        
        # Return trip
        key_return = f"{task_id}_{dest_node}"
        if key_return not in time_matrix: return False
        t_return = time_matrix[key_return]
        
        # Time Check
        if start_time + serv_dur + t_return > horizon: return False
        
        # Fuel Check (Current route fuel + new leg + service + return)
        current_fuel = 0
        route = current_sol.routes[tug_id]
        curr_node = base_id
        curr_time = 0
        
        # Calculate existing fuel consumption
        for next_task in route:
            move_key = f"{curr_node}_{next_task}"
            move_time = time_matrix.get(move_key, 0)
            current_fuel += get_fuel_usage(tug_id, move_time, False)
            current_fuel += get_fuel_usage(tug_id, problem_state['task_service_time'][next_task-1], True)
            curr_node = next_task
        
        # Leg to new task
        new_leg_time = time_matrix.get(f"{curr_node}_{task_id}", 0)
        added_fuel = get_fuel_usage(tug_id, new_leg_time, False)
        added_fuel += get_fuel_usage(tug_id, serv_dur, True)
        added_fuel += get_fuel_usage(tug_id, t_return, False)
        
        if current_fuel + added_fuel > tug_fuel_cap[tug_id]:
            return False
            
        return True

    # 2. Base Capacity Check
    base_usage = {b: 0 for b in range(-num_bases, 0)}
    for tid, b_id in enumerate(tug_base_map):
        if len(current_sol.routes[tid]) > 0:
            base_usage[b_id] += 1

    # 3. Savings Calculation (Task pairs i -> j)
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            # Representative savings (using average base proximity)
            s_val = 0
            for b_idx in range(1, num_bases + 1):
                b_node, d_node = -b_idx, num_tasks + b_idx
                k1, k2, k3 = f"{b_node}_{i}", f"{j}_{d_node}", f"{i}_{j}"
                if all(k in time_matrix for k in [k1, k2, k3]):
                    s_val = max(s_val, time_matrix[k1] + time_matrix[k2] - time_matrix[k3])
            if s_val > 0:
                savings.append({'i': i, 'j': j, 'val': s_val})
    
    savings.sort(key=lambda x: x['val'], reverse=True)

    # 4. Try to apply savings by extending routes
    for link in savings:
        i, j = link['i'], link['j']
        # Look for tugboats ending at i
        for tid, route in enumerate(current_sol.routes):
            if route and route[-1] == i and j not in completed_tasks:
                arr_j = current_sol.task_start_times[i] + problem_state['task_service_time'][i-1] + time_matrix.get(f"{i}_{j}", 0)
                start_j = max(arr_j, problem_state['task_time_window_lower'][j-1])
                
                if start_j <= problem_state['task_time_window_upper'][j-1] and check_feasibility(tid, j, start_j):
                    # Check if Task j needs more than one tugboat (HP requirement)
                    needed_hp = problem_state['task_min_horsepower'][j-1]
                    if tug_hp[tid] >= needed_hp:
                        return AppendTaskOperator(tugboat_ids=tid, task_id=j, start_time=start_j), algorithm_data

    # 5. Fallback: Robust Greedy Assignment (Handles Collaborative HP)
    for task_id in uncompleted_tasks:
        min_hp_req = problem_state['task_min_horsepower'][task_id-1]
        max_tugs_req = problem_state['task_max_tugs'][task_id-1]
        
        possible_tugs = []
        for tid, b_id in enumerate(tug_base_map):
            # If boat is empty, check base capacity
            if not current_sol.routes[tid] and base_usage[b_id] >= base_cap[abs(b_id)-1]:
                continue
                
            # Calculate start time
            curr_node = current_sol.routes[tid][-1] if current_sol.routes[tid] else b_id
            curr_time = 0
            if current_sol.routes[tid]:
                last_t = current_sol.routes[tid][-1]
                curr_time = current_sol.task_start_times[last_t] + problem_state['task_service_time'][last_t-1]
            
            arr_time = curr_time + time_matrix.get(f"{curr_node}_{task_id}", 0)
            start_t = max(arr_time, problem_state['task_time_window_lower'][task_id-1])
            
            if start_t <= problem_state['task_time_window_upper'][task_id-1] and check_feasibility(tid, task_id, start_t):
                possible_tugs.append((tid, start_t))
        
        # Sort tugs by start time and HP
        possible_tugs.sort(key=lambda x: (x[1], -tug_hp[x[0]]))
        
        selected_tugs = []
        current_hp = 0
        earliest_start = 0
        
        for tid, t_start in possible_tugs:
            selected_tugs.append(tid)
            current_hp += tug_hp[tid]
            earliest_start = max(earliest_start, t_start)
            if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_req:
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=earliest_start), algorithm_data
            if len(selected_tugs) >= max_tugs_req:
                break

    return None, algorithm_data