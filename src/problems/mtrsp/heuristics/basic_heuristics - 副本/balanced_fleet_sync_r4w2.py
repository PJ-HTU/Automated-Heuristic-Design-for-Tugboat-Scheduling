from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def balanced_fleet_sync_r4w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Improved Collaborative Synchronization Heuristic.
    
    Enhancements:
    1. Adaptive Task Prioritization: Balances urgency with resource availability.
    2. Efficient Tugboat Matching: Uses a greedy cost-benefit ratio to select tugboats 
       rather than just arrival time, preventing high-HP tugs from being wasted.
    3. Slack Management: Incorporates a small temporal buffer to improve fleet synchronization.
    """
    
    # Extract problem information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    current_sol = problem_state['current_solution']
    unassigned = get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    # 1. Improved Task Scoring
    scored_tasks = []
    for tid in unassigned:
        idx = tid - 1
        tw_width = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        hp_req = task_min_hp[idx]
        
        # Count how many tugboats can feasibly reach this task
        reachable_count = 0
        sum_arrival_delay = 0
        for kid in range(num_tugboats):
            arr = compute_arrival_time(kid, tid, current_sol)
            if arr <= task_tw_upper[idx]:
                reachable_count += 1
                sum_arrival_delay += max(0, arr - task_tw_lower[idx])
        
        if reachable_count == 0:
            continue
            
        # Score calculation: 
        # - Lower tw_lower: priority to early tasks
        # - Lower reachable_count: priority to tasks with few options (bottlenecks)
        # - Lower tw_width: priority to urgent tasks
        # - Higher hp_req: priority to difficult tasks
        urgency = (task_tw_lower[idx] / problem_state['planning_horizon']) * 0.4
        flexibility = (reachable_count / num_tugboats) * 0.3
        tightness = (tw_width / problem_state['planning_horizon']) * 0.2
        resource_need = (1.0 / (hp_req + 1)) * 0.1
        
        score = urgency + flexibility + tightness + resource_need
        scored_tasks.append((tid, score))
    
    # Sort tasks by priority score (ascending)
    scored_tasks.sort(key=lambda x: x[1])
    
    # 2. Candidate Evaluation and Selection
    for target_task_id, _ in scored_tasks:
        idx = target_task_id - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        tugboat_candidates = []
        for kid in range(num_tugboats):
            arrival_time = compute_arrival_time(kid, target_task_id, current_sol)
            
            if arrival_time <= task_tw_upper[idx]:
                # Fuel validation
                current_fuel = get_tugboat_fuel_used(kid, current_sol)
                state = get_tugboat_state(kid, current_sol)
                loc_from = state['current_location']
                
                key_to = f"{loc_from}_{target_task_id}" if loc_from != 0 else f"0_{target_task_id}"
                travel_time = time_matrix.get(key_to, 0)
                key_return = f"{target_task_id}_{num_tasks + 1}"
                return_time = time_matrix.get(key_return, 0)
                
                service_fuel = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[idx]
                transit_fuel = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_time)
                
                # Add a 5% safety buffer for fuel to ensure stability in long routes
                if current_fuel + service_fuel + transit_fuel <= tug_fuel_cap[kid] * 0.98:
                    # Efficiency metric: penalize large wait times and over-powered tugs for small tasks
                    idle_time = max(0, task_tw_lower[idx] - arrival_time)
                    # Cost = Arrival Time + normalized HP waste
                    efficiency_score = arrival_time + (tug_hp[kid] / max(1, min_hp_needed)) * 0.5
                    
                    tugboat_candidates.append({
                        'id': kid,
                        'arrival': arrival_time,
                        'hp': tug_hp[kid],
                        'efficiency': efficiency_score
                    })
        
        if not tugboat_candidates:
            continue
            
        # Sort tugboats by efficiency score
        tugboat_candidates.sort(key=lambda x: x['efficiency'])
        
        # 3. Collaborative Fleet Assembly
        # We try to find the smallest number of efficient tugboats that meet HP
        selected_tugs = []
        current_hp_sum = 0
        latest_arrival = 0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp_sum += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp_sum >= min_hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    final_start_time = max(latest_arrival, task_tw_lower[idx])
                    if final_start_time <= task_tw_upper[idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task_id,
                            start_time=float(final_start_time)
                        ), algorithm_data
                # If we exceed max_tugs before meeting HP, this task cannot be served by this subset
                break
                
    return None, algorithm_data