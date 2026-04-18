from src.problems.mtrsp.components import *
import math

def greedy_slack_robust_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Improved greedy heuristic with robust feasibility checking.
    Prioritizes tasks by urgency and ensures fuel, time, and horsepower 
    constraints are strictly met for all assigned tugboats.
    """
    current_sol = problem_state['current_solution']
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks(current_sol)
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Rank tasks: Priority to those with tight windows and earlier deadlines
    task_rankings = []
    for tid in unassigned_tasks:
        idx = tid - 1
        tw_lower = problem_state['task_time_window_lower'][idx]
        tw_upper = problem_state['task_time_window_upper'][idx]
        # Urgency is primarily driven by the latest start time
        urgency = tw_upper * 0.8 + tw_lower * 0.2
        task_rankings.append((tid, urgency))
    
    # Sort by urgency ascending
    task_rankings.sort(key=lambda x: x[1])

    num_tasks = problem_state['num_tasks']
    depot_end_node = f"{num_tasks + 1}"

    # 2. Try to assign the most urgent feasible task
    for task_id, _ in task_rankings:
        idx = task_id - 1
        min_hp_req = problem_state['task_min_horsepower'][idx]
        max_tugs_req = problem_state['task_max_tugs'][idx]
        tw_start = problem_state['task_time_window_lower'][idx]
        tw_end = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]

        tugboat_candidates = []
        for k in range(problem_state['num_tugboats']):
            # A. Time Feasibility
            arrival_time = compute_arrival_time(k, task_id, current_sol)
            ready_time = max(arrival_time, tw_start)
            
            if ready_time > tw_end:
                continue
            
            finish_time = ready_time + duration
            
            # B. Return to Depot Feasibility (Time)
            # From task_id exit to depot
            time_to_depot_key = f"{task_id}_{depot_end_node}"
            time_to_depot = problem_state['time_matrix'].get(time_to_depot_key, 0.0)
            if finish_time + time_to_depot > problem_state['planning_horizon']:
                continue

            # C. Fuel Feasibility
            # Current fuel used
            fuel_used_so_far = get_tugboat_fuel_used(k, current_sol)
            
            # Fuel for transit to this task
            t_state = get_tugboat_state(k, current_sol)
            loc_start = t_state['current_location']
            transit_key = f"{loc_start}_{task_id}"
            transit_time = problem_state['time_matrix'].get(transit_key, 0.0)
            transit_fuel = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * transit_time
            
            # Fuel for service
            service_fuel = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * duration
            
            # Fuel for return to depot (essential for feasibility)
            return_fuel = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * time_to_depot
            
            total_projected_fuel = fuel_used_so_far + transit_fuel + service_fuel + return_fuel
            if total_projected_fuel > problem_state['tugboat_fuel_capacity'][k]:
                continue
                
            # If all checks pass, consider this tugboat
            tugboat_candidates.append({
                'id': k,
                'ready_time': ready_time,
                'hp': problem_state['tugboat_horsepower'][k],
                'efficiency': problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
            })

        if not tugboat_candidates:
            continue

        # Sort candidates to prioritize those who can start earliest, then by fuel efficiency
        tugboat_candidates.sort(key=lambda x: (x['ready_time'], x['efficiency']))

        selected_tugs = []
        accumulated_hp = 0.0
        max_ready_time = 0.0

        for tug in tugboat_candidates:
            selected_tugs.append(tug['id'])
            accumulated_hp += tug['hp']
            max_ready_time = max(max_ready_time, tug['ready_time'])
            
            # Check if we met requirements
            if accumulated_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_req:
                break

        # Final Verification of combined requirements
        if accumulated_hp >= min_hp_req and len(selected_tugs) <= max_tugs_req:
            # Re-verify that the max_ready_time (synchronized start) doesn't push any tugboat over its tw_end
            is_synchronized_feasible = True
            for tug_id in selected_tugs:
                # We need to re-check arrival for the specific combined start time
                # but since max_ready_time >= individual ready_times, we only check the window upper bound
                if max_ready_time > tw_end:
                    is_synchronized_feasible = False
                    break
            
            if is_synchronized_feasible:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=max_ready_time
                ), algorithm_data

    return None, algorithm_data