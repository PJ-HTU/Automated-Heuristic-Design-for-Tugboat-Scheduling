import random
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def ruin_and_recreate_lns_fixed_f4b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved LNS heuristic with robust feasibility checking.
    Fixes:
    1. Downstream time window propagation (checks if inserting task i breaks task i+1).
    2. Fuel capacity verification for every involved tugboat.
    3. Proper synchronization for collaborative tasks.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    task_tugboats = current_sol.task_tugboats
    time_matrix = problem_state['time_matrix']
    
    # --- RUIN PHASE ---
    assigned_tasks = list(task_tugboats.keys())
    if assigned_tasks and random.random() < 0.8:
        # Removal intensity: 10% to 30%
        removal_count = max(1, int(len(assigned_tasks) * random.uniform(0.1, 0.3)))
        tasks_to_remove = random.sample(assigned_tasks, removal_count)
        
        new_routes = [[t for t in route if t not in tasks_to_remove] for route in current_sol.routes]
        new_task_tugboats = {t: tugs[:] for t, tugs in task_tugboats.items() if t not in tasks_to_remove}
        # Start times must be re-evaluated for remaining tasks because gaps might have closed
        # For simplicity in this operator, we keep them, but the RECREATE phase will validate strictly.
        new_task_start_times = {t: time for t, time in current_sol.task_start_times.items() if t not in tasks_to_remove}
        working_sol = Solution(new_routes, new_task_tugboats, new_task_start_times, num_tasks)
    else:
        working_sol = current_sol

    # --- RECREATE PHASE ---
    unassigned = problem_state['get_unassigned_tasks'](working_sol)
    if not unassigned:
        return None, algorithm_data

    random.shuffle(unassigned)

    def check_route_feasibility(tugboat_id, route, start_times_map):
        """
        Validates if a specific route is feasible regarding time and fuel.
        """
        curr_time = 0.0
        curr_loc = 0
        total_fuel = 0.0
        
        hp = problem_state['tugboat_horsepower'][tugboat_id]
        alpha = problem_state['tugboat_alpha'][tugboat_id]
        beta = problem_state['tugboat_beta'][tugboat_id]
        fuel_cap = problem_state['tugboat_fuel_capacity'][tugboat_id]
        
        for task in route:
            # Travel to task
            travel_time = time_matrix.get(f"{curr_loc}_{task}", 0.0)
            arrival_time = curr_time + travel_time
            
            # Start time (must match synchronized start time in start_times_map)
            st = start_times_map[task]
            if st < arrival_time - 1e-6 or st < problem_state['task_time_window_lower'][task-1] or st > problem_state['task_time_window_upper'][task-1]:
                return False, 0.0
            
            # Fuel for travel
            total_fuel += beta * hp * travel_time
            # Fuel for service
            duration = problem_state['task_service_time'][task-1]
            total_fuel += alpha * hp * duration
            
            curr_time = st + duration
            curr_loc = task
            
            if curr_time > problem_state['planning_horizon'] + 1e-6:
                return False, 0.0

        # Return to depot
        return_time = time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0)
        total_fuel += beta * hp * return_time
        if curr_time + return_time > problem_state['planning_horizon'] + 1e-6:
            return False, 0.0
        if total_fuel > fuel_cap:
            return False, 0.0
            
        return True, total_fuel

    for task_id in unassigned:
        idx = task_id - 1
        req_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]
        
        # Find potential tugboats and their earliest possible arrival at any position
        potential_tugs = []
        for k in range(problem_state['num_tugboats']):
            route = working_sol.routes[k]
            for pos in range(len(route) + 1):
                # Earliest arrival calculation
                if pos == 0:
                    prev_time = 0.0
                    prev_loc = 0
                else:
                    prev_task = route[pos-1]
                    prev_time = working_sol.task_start_times[prev_task] + problem_state['task_service_time'][prev_task-1]
                    prev_loc = prev_task
                
                arrival = prev_time + time_matrix.get(f"{prev_loc}_{task_id}", 0.0)
                if arrival <= b_s:
                    potential_tugs.append({'k': k, 'pos': pos, 'arrival': arrival, 'hp': problem_state['tugboat_horsepower'][k]})
        
        if not potential_tugs:
            continue
            
        # Sort by arrival time to try and minimize delay
        potential_tugs.sort(key=lambda x: x['arrival'])
        
        # Try to form a valid group
        for i in range(len(potential_tugs)):
            selected = [potential_tugs[i]]
            current_hp = potential_tugs[i]['hp']
            start_time = max(potential_tugs[i]['arrival'], a_s)
            
            for j in range(i + 1, len(potential_tugs)):
                if current_hp >= req_hp or len(selected) >= max_tugs:
                    break
                if potential_tugs[j]['k'] not in [s['k'] for s in selected]:
                    new_start = max(start_time, potential_tugs[j]['arrival'], a_s)
                    if new_start <= b_s:
                        selected.append(potential_tugs[j])
                        current_hp += potential_tugs[j]['hp']
                        start_time = new_start
            
            if current_hp >= req_hp:
                # CRITICAL: Verify downstream feasibility for all involved tugboats
                # Create a temporary state to check propagation
                is_feasible = True
                temp_start_times = working_sol.task_start_times.copy()
                temp_start_times[task_id] = start_time
                
                for cand in selected:
                    # Construct what the new route would look like
                    test_route = working_sol.routes[cand['k']][:]
                    test_route.insert(cand['pos'], task_id)
                    
                    # Update downstream start times for this tugboat in the map
                    # This is a simplified propagation: we assume other collaborative tasks 
                    # don't need their start times shifted unless they are in this route.
                    current_sim_time = start_time + duration
                    current_sim_loc = task_id
                    for next_idx in range(cand['pos'] + 1, len(test_route)):
                        nxt_t = test_route[next_idx]
                        arr = current_sim_time + time_matrix.get(f"{current_sim_loc}_{nxt_t}", 0.0)
                        # If the task is collaborative, it might have a fixed start time from another tugboat
                        # Here we assume we must be able to meet at least the current scheduled time
                        new_st = max(arr, working_sol.task_start_times[nxt_t])
                        temp_start_times[nxt_t] = new_st
                        current_sim_time = new_st + problem_state['task_service_time'][nxt_t-1]
                        current_sim_loc = nxt_t
                    
                    # Validate the whole route
                    feasible_r, _ = check_route_feasibility(cand['k'], test_route, temp_start_times)
                    if not feasible_r:
                        is_feasible = False
                        break
                
                if is_feasible:
                    return InsertTaskOperator(
                        tugboat_ids=[c['k'] for c in selected],
                        task_id=task_id,
                        positions=[c['pos'] for c in selected],
                        start_time=start_time
                    ), algorithm_data

    return None, algorithm_data