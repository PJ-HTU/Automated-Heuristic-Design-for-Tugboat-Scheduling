from src.problems.mtrsp.components import *
import numpy as np
import random

def synergistic_greedy_insertion_v8p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    Instance characteristics: 
    - Low differentiation suggests a tight constraint landscape or highly uniform task distribution.
    - Strategy: Synergistic Greedy Insertion. Focuses on 'Tightest Window - Highest Horsepower' 
      prioritization while using a multi-tugboat synergy score to select the best group of 
      tugboats for collaborative tasks in a single step.
    """
    
    # 1. Initialize or update algorithm data
    if "processed_tasks" not in algorithm_data:
        algorithm_data["processed_tasks"] = set()
    
    current_sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned:
        # No tasks left to assign, return a dummy/null operator or a small shift
        # In this framework, we usually return the best possible found or a random feasible move
        return None, algorithm_data

    # 2. Prioritize tasks based on "Difficulty Score"
    # Difficulty = (Min HP / Time Window Width) * (1 / Service Time)
    task_scores = []
    for tid in unassigned:
        idx = tid - 1
        window = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        window = max(window, 0.1)
        hp_req = problem_state['task_min_horsepower'][idx]
        duration = problem_state['task_service_time'][idx]
        
        # Instance 31 specific: High HP tasks with narrow windows are the bottlenecks
        score = (hp_req / window) * (1.0 / duration)
        task_scores.append((score, tid))
    
    # Sort tasks by difficulty descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Try to find a feasible insertion for the most difficult tasks
    for _, target_task_id in task_scores:
        idx = target_task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        dur = problem_state['task_service_time'][idx]
        
        # Evaluate all tugboats for this task
        candidate_tugs = []
        for kid in range(problem_state['num_tugboats']):
            state = problem_state['get_tugboat_state'](kid, current_sol)
            arrival_time = problem_state['compute_arrival_time'](kid, target_task_id, current_sol)
            
            # Earliest start at this tugboat's availability
            earliest_start = max(a_s, arrival_time)
            
            if earliest_start <= b_s:
                # Calculate potential fuel impact (travel to task)
                loc_from = state['current_location']
                dist_key = f"{loc_from}_{target_task_id}"
                travel_time = problem_state['time_matrix'].get(dist_key, 100.0)
                
                # Check fuel capacity (rough check)
                fuel_used = problem_state['get_tugboat_fuel_used'](kid, current_sol)
                travel_fuel = problem_state['tugboat_beta'][kid] * problem_state['tugboat_horsepower'][kid] * travel_time
                service_fuel = problem_state['tugboat_alpha'][kid] * problem_state['tugboat_horsepower'][kid] * dur
                
                if fuel_used + travel_fuel + service_fuel <= problem_state['tugboat_fuel_capacity'][kid]:
                    candidate_tugs.append({
                        'id': kid,
                        'earliest_start': earliest_start,
                        'hp': problem_state['tugboat_horsepower'][kid],
                        'fuel_eff': problem_state['tugboat_beta'][kid],
                        'pos': state['num_tasks_assigned']
                    })
        
        if not candidate_tugs:
            continue
            
        # Group tugboats by their earliest start time to find synergistic clusters
        # Sort by earliest start time primarily, then by efficiency
        candidate_tugs.sort(key=lambda x: (x['earliest_start'], x['fuel_eff']))
        
        # Greedy selection of tugboats to satisfy HP requirement
        selected_tugs = []
        current_hp = 0.0
        max_ready_time = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            max_ready_time = max(max_ready_time, tug['earliest_start'])
            
            if current_hp >= min_hp:
                break
        
        # Validate selection
        if current_hp >= min_hp and len(selected_tugs) <= max_tugs:
            # Final check on start time against window
            final_start_time = max(a_s, max_ready_time)
            if final_start_time <= b_s:
                # Success: Create the operator
                t_ids = [t['id'] for t in selected_tugs]
                positions = [t['pos'] for t in selected_tugs]
                
                algorithm_data["processed_tasks"].add(target_task_id)
                
                return InsertTaskOperator(
                    tugboat_ids=t_ids,
                    task_id=target_task_id,
                    positions=positions,
                    start_time=final_start_time
                ), algorithm_data

    # If no task can be inserted greedily, return None (Hyper-heuristic will switch)
    return None, algorithm_data