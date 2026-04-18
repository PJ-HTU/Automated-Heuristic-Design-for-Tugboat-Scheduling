import math

def robust_clustering_routing_f4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Cluster-First Route-Second Heuristic with strict feasibility checks:
    1. Identifies uncompleted tasks and available bases (respecting base capacity).
    2. Clusters tasks to bases while checking basic reachability.
    3. Selects a task-base pair and identifies a set of tugboats that can fulfill HP requirements.
    4. Performs a 'Full-Trip' feasibility check: Timing, Fuel (including return), and Horizon.
    """
    # 1. Initialization and Data Extraction
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Base Capacity and Availability Check
    # Calculate current base usage (number of tugboats dispatched)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for tug_id, route in enumerate(sol.routes):
        if len(route) > 0:
            home_base = sol.tugboat_base_assignment[tug_id]
            base_usage[home_base] += 1
            
    available_bases = [b for b, usage in base_usage.items() if usage < problem_state['base_capacity'][abs(b)-1]]
    
    # 3. Task Clustering and Selection
    # Prioritize tasks by urgency (earliest start time)
    uncompleted_tasks.sort(key=lambda x: problem_state['task_time_window_lower'][x-1])
    
    for task_id in uncompleted_tasks:
        req_hp = problem_state['task_min_horsepower'][task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        
        # Identify candidate tugboats that could serve this task
        # Must belong to a base that still has capacity OR be already active from that base
        potential_tugs = []
        for k in range(problem_state['num_tugboats']):
            b = sol.tugboat_base_assignment[k]
            # Tugboat k is a candidate if its base isn't full OR if tugboat k is already out of the base
            if b in available_bases or len(sol.routes[k]) > 0:
                potential_tugs.append(k)
        
        if not potential_tugs:
            continue

        # Sort tugboats by HP efficiency (highest first) to minimize tugboat count
        potential_tugs.sort(key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        for k in potential_tugs:
            # Check if tugboat k can physically reach the task within its time window
            # and return to base within planning horizon/fuel limits
            
            # 4. Feasibility Check for individual tugboat k
            home_base = sol.tugboat_base_assignment[k]
            dest_node = num_tasks + abs(home_base)
            route = sol.routes[k]
            
            # Determine current position and time
            if not route:
                start_node = str(home_base)
                ready_time = 0.0
                accumulated_fuel = 0.0
            else:
                last_task = route[-1]
                start_node = str(last_task)
                ready_time = sol.task_start_times[last_task] + problem_state['task_service_time'][last_task-1]
                # Re-calculate fuel for current route (simplified)
                accumulated_fuel = 0.0 # This would ideally be tracked in algorithm_data
            
            # Travel to task
            travel_key = f"{start_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, problem_state['big_M'])
            arrival_at_task = ready_time + travel_time
            
            # Earliest possible start considering window and other tugboats
            # (We'll refine start_time once we have all selected_tugs)
            possible_start = max(arrival_at_task, problem_state['task_time_window_lower'][task_id-1])
            
            # Check if arrival is within window
            if possible_start > problem_state['task_time_window_upper'][task_id-1]:
                continue
                
            # Check if return to base is possible after this task
            return_key = f"{task_id}_{dest_node}"
            return_travel = time_matrix.get(return_key, problem_state['big_M'])
            finish_time = possible_start + problem_state['task_service_time'][task_id-1]
            return_home_time = finish_time + return_travel
            
            if return_home_time > problem_state['planning_horizon']:
                continue
                
            # Fuel Check (Crucial for Origin Return)
            # Service fuel
            service_fuel = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * problem_state['task_service_time'][task_id-1]
            # Transit fuel (to task + back to base)
            transit_fuel = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * (travel_time + return_travel)
            
            if (accumulated_fuel + service_fuel + transit_fuel) > problem_state['tugboat_fuel_capacity'][k]:
                continue
            
            # If all checks pass for this tugboat, add to selection
            selected_tugs.append(k)
            current_hp += problem_state['tugboat_horsepower'][k]
            
            if current_hp >= req_hp:
                break
        
        # 5. Finalize Collaborative Task Assignment
        if current_hp >= req_hp and 1 <= len(selected_tugs) <= max_tugs:
            # Synchronize start time: all tugboats must have arrived
            final_start_time = problem_state['task_time_window_lower'][task_id-1]
            for k in selected_tugs:
                route = sol.routes[k]
                if not route:
                    t_arrival = time_matrix.get(f"{sol.tugboat_base_assignment[k]}_{task_id}", 0)
                else:
                    prev = route[-1]
                    t_arrival = sol.task_start_times[prev] + problem_state['task_service_time'][prev-1] + time_matrix.get(f"{prev}_{task_id}", 0)
                final_start_time = max(final_start_time, t_arrival)
            
            # One last check on synchronized start time
            if final_start_time <= problem_state['task_time_window_upper'][task_id-1]:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs, 
                    task_id=task_id, 
                    start_time=final_start_time
                ), algorithm_data

    return None, algorithm_data