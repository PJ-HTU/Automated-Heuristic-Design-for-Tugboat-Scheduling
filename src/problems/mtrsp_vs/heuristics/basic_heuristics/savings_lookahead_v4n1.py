import math
import random

def savings_lookahead_v4n1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Savings-based constructive heuristic that prioritizes task assignments 
    based on transit distance reduction and multi-tugboat synchronization.
    
    Strategy: Unexplored (Savings-based merging / Spatial proximity).
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_mat = problem_state['distance_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    speed_vals = problem_state['speed_values']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify unsolved tasks
    unsolved = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    if not unsolved:
        return None, algorithm_data

    # 2. Track current state of each tugboat
    # End node: -1 is depot start, 1..N are tasks
    tug_end_times = [0.0] * num_tugs
    tug_positions = [-1] * num_tugs # -1 represents depot 0
    
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            tug_positions[k] = last_task
            # Estimate finish time of last task
            start_t = current_sol.task_start_times[last_task]
            speed_idx = current_sol.task_service_speeds[last_task]
            service_dist = problem_state['task_service_distance'][last_task-1]
            finish_t = start_t + (service_dist / speed_vals[speed_idx])
            tug_end_times[k] = finish_t

    # 3. Calculate Savings and Feasibility for each unsolved task
    best_task = None
    best_operator = None
    max_saving = -float('inf')

    for s_idx in unsolved:
        s = s_idx 
        # Calculate potential savings: S_ij = d(i, depot) + d(depot, j) - d(i, j)
        # Here we look for tugboats k that can reach task s
        
        possible_tugs = []
        for k in range(num_tugs):
            pos_i = tug_positions[k]
            # Key for distance matrix
            from_key = f"0_{s}" if pos_i == -1 else f"{pos_i}_{s}"
            d_is = dist_mat.get(from_key, 1e6)
            
            # Simple temporal check (using fast speed for reachability)
            earliest_arr = tug_end_times[k] + (d_is / speed_vals[2])
            if earliest_arr <= tw_upper[s-1]:
                # Calculate "Saving" (distance reduced compared to returning to depot)
                # d(i, n+1) + d(0, s) - d(i, s)
                d_i_depot = 0 if pos_i == -1 else dist_mat.get(f"{pos_i}_{num_tasks+1}", 0)
                d_0_s = dist_mat.get(f"0_{s}", 0)
                saving = d_i_depot + d_0_s - d_is
                possible_tugs.append((k, saving, earliest_arr))
        
        # Sort tugs by saving descending
        possible_tugs.sort(key=lambda x: x[1], reverse=True)
        
        # Check HP and Max Tug constraints
        required_hp = task_min_hp[s-1]
        selected_tugs = []
        current_hp = 0.0
        
        for k, sav, arr in possible_tugs:
            if len(selected_tugs) < task_max_tugs[s-1]:
                selected_tugs.append((k, sav, arr))
                current_hp += tug_hp[k]
                if current_hp >= required_hp:
                    break
        
        if current_hp >= required_hp:
            # Task is feasible with this subset
            total_task_saving = sum(t[1] for t in selected_tugs)
            
            # Determine start time (max of arrival times and window lower)
            actual_start = max(tw_lower[s-1], max(t[2] for t in selected_tugs))
            
            if total_task_saving > max_saving:
                max_saving = total_task_saving
                # Create AppendTaskOperator
                t_ids = [t[0] for t in selected_tugs]
                # Determine transit speeds (use medium by default or adjust if tight)
                t_speeds_to = []
                for t in selected_tugs:
                    k_id, _, arr_fast = t
                    pos_i = tug_positions[k_id]
                    dist_to = dist_mat.get(f"0_{s}" if pos_i == -1 else f"{pos_i}_{s}", 0)
                    # Try medium speed (idx 1)
                    if tug_end_times[k_id] + (dist_to / speed_vals[1]) <= actual_start:
                        t_speeds_to.append(1)
                    else:
                        t_speeds_to.append(2)

                best_task = s
                from .operators import AppendTaskOperator
                best_operator = AppendTaskOperator(
                    tugboat_ids=t_ids,
                    task_id=s,
                    start_time=actual_start,
                    service_speed=1, # Default to medium
                    transit_speeds_to=t_speeds_to
                )

    if best_operator:
        return best_operator, algorithm_data
    
    return None, algorithm_data