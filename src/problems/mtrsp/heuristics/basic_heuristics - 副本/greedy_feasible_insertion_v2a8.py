import random
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def greedy_feasible_insertion_v2a8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Greedy Insertion heuristic that strictly enforces feasibility:
    1. Checks fuel capacity (including return to depot).
    2. Synchronizes start times for collaborative tasks.
    3. Respects time windows and planning horizons.
    4. Validates horsepower and max tugboat constraints.
    """
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    unassigned = problem_state['get_unassigned_tasks']()
    
    if not unassigned:
        return None, algorithm_data

    # Shuffle unassigned tasks to explore different areas of the solution space
    random.shuffle(unassigned)
    
    for target_task in unassigned:
        idx = target_task - 1
        h_req = problem_state['task_min_horsepower'][idx]
        max_k = problem_state['task_max_tugs'][idx]
        t_window_low = problem_state['task_time_window_lower'][idx]
        t_window_high = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]
        
        # Filter tugboats that can actually reach this task within the time window
        candidate_tugs = []
        for k in range(num_tugs):
            tug_state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, target_task)
            
            # Earliest start for this specific tugboat
            earliest_start = max(arrival_time, t_window_low)
            
            # Basic Time Feasibility
            if earliest_start > t_window_high:
                continue
            if earliest_start + duration > problem_state['planning_horizon']:
                continue
                
            candidate_tugs.append({
                'id': k,
                'earliest_start': earliest_start,
                'hp': problem_state['tugboat_horsepower'][k],
                'pos': tug_state['num_tasks_assigned']
            })
            
        if not candidate_tugs:
            continue

        # Sort tugboats by horsepower (descending) to satisfy requirements with fewer vessels
        candidate_tugs.sort(key=lambda x: x['hp'], reverse=True)
        
        selected_tugs = []
        accumulated_hp = 0.0
        
        for tug in candidate_tugs:
            # Try adding this tugboat to the team
            temp_team = selected_tugs + [tug]
            
            # Start time must be the maximum of all arrivals in the team
            synced_start = max(t['earliest_start'] for t in temp_team)
            
            # Check if synced start still fits the window
            if synced_start > t_window_high:
                continue
            
            # Fuel Feasibility Check
            # We must ensure the tugboat has fuel for: current_route + travel_to_task + service + return_to_depot
            k_id = tug['id']
            hp_k = problem_state['tugboat_horsepower'][k_id]
            alpha = problem_state['tugboat_alpha'][k_id]
            beta = problem_state['tugboat_beta'][k_id]
            
            # 1. Fuel already spent
            current_fuel = problem_state['get_tugboat_fuel_used'](k_id)
            
            # 2. Fuel for new task service
            service_fuel = alpha * hp_k * duration
            
            # 3. Fuel for travel to this task (already in current_fuel if we use get_tugboat_fuel_used? 
            # No, that function looks at the current route. We need to subtract the old return-to-depot 
            # and add travel-to-task + return-to-depot)
            tug_state = problem_state['get_tugboat_state'](k_id)
            last_loc = tug_state['current_location']
            
            # Travel from last task exit to new task entrance
            dist_key_to = f"{last_loc}_{target_task}"
            travel_time_to = problem_state['time_matrix'].get(dist_key_to, problem_state['big_M'])
            
            # Travel from new task exit to depot
            dist_key_back = f"{target_task}_{num_tasks + 1}"
            travel_time_back = problem_state['time_matrix'].get(dist_key_back, problem_state['big_M'])
            
            # Old travel from last task exit to depot (to be removed)
            if last_loc == 0:
                old_back_time = 0 
            else:
                old_back_time = problem_state['time_matrix'].get(f"{last_loc}_{num_tasks+1}", 0)
            
            additional_fuel = (service_fuel + 
                               beta * hp_k * (travel_time_to + travel_time_back) - 
                               beta * hp_k * old_back_time)
            
            if current_fuel + additional_fuel > problem_state['tugboat_fuel_capacity'][k_id]:
                continue
            
            # If all checks pass, add to team
            selected_tugs.append(tug)
            accumulated_hp += tug['hp']
            
            # Check if we satisfied task requirements
            if accumulated_hp >= h_req:
                # Success! Construct the operator
                final_tugs = [t['id'] for t in selected_tugs]
                final_positions = [t['pos'] for t in selected_tugs]
                final_start = max(t['earliest_start'] for t in selected_tugs)
                
                return InsertTaskOperator(
                    tugboat_ids=final_tugs,
                    task_id=target_task,
                    positions=final_positions,
                    start_time=final_start
                ), algorithm_data
            
            if len(selected_tugs) >= max_k:
                break # Cannot add more tugboats to this task

    # Fallback: if no task can be feasibly inserted, return None
    return None, algorithm_data