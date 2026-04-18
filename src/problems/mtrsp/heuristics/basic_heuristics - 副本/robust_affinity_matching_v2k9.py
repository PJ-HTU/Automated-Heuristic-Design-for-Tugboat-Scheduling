from src.problems.mtrsp.components import *
import numpy as np

def robust_affinity_matching_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Improved heuristic focusing on feasibility-first task assignment.
    Ensures HP, Time Windows, Fuel Capacity, and Planning Horizon are strictly respected.
    """
    # 1. Extract input data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Score tasks by urgency and requirement
    task_scores = {}
    for tid in unassigned_tasks:
        idx = tid - 1
        tw_width = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        hp_req = task_min_hp[idx]
        task_scores[tid] = hp_req / tw_width

    sorted_tasks = sorted(unassigned_tasks, key=lambda x: task_scores[x], reverse=True)

    best_op = None
    best_score = float('inf')

    # 3. Evaluate tasks with strict feasibility
    for tid in sorted_tasks[:10]:  # Check top 10 most "difficult" tasks
        t_idx = tid - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        duration = task_duration[t_idx]
        
        candidate_tugs = []
        for k in range(num_tugboats):
            state = get_tugboat_state(k)
            arrival_time = compute_arrival_time(k, tid)
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            # Constraint: Time Window
            if start_time > task_tw_upper[t_idx]:
                continue
                
            # Constraint: Planning Horizon (including return to depot)
            return_key = f"{tid}_{num_tasks + 1}"
            return_travel_time = time_matrix.get(return_key, 0.0)
            if start_time + duration + return_travel_time > planning_horizon:
                continue
            
            # Constraint: Fuel Capacity
            # Current + Travel to task + Service + Return to depot
            current_fuel = get_tugboat_fuel_used(k)
            travel_to_time = arrival_time - state['current_time']
            travel_fuel = tug_beta[k] * tug_hp[k] * travel_to_time
            service_fuel = tug_alpha[k] * tug_hp[k] * duration
            return_fuel = tug_beta[k] * tug_hp[k] * return_travel_time
            
            if current_fuel + travel_fuel + service_fuel + return_fuel > tug_fuel_cap[k]:
                continue
                
            candidate_tugs.append({
                'id': k,
                'start_time': start_time,
                'hp': tug_hp[k],
                'cost': travel_fuel + service_fuel
            })
        
        # Sort tugboats by cost efficiency
        candidate_tugs.sort(key=lambda x: x['cost'])
        
        # Greedy selection to meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        required_start = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            required_start = max(required_start, tug['start_time'])
            
            if current_hp >= min_hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Final feasibility check: Does the latest start time still fit everyone's TW?
                    if required_start <= task_tw_upper[t_idx]:
                        # Scoring: Priority to lower fuel and earlier completion
                        score = sum(t['cost'] for t in candidate_tugs if t['id'] in selected_tugs)
                        score += required_start * 10
                        
                        if score < best_score:
                            best_score = score
                            best_op = AppendTaskOperator(
                                tugboat_ids=selected_tugs,
                                task_id=tid,
                                start_time=required_start
                            )
                break
                
    if best_op:
        return best_op, algorithm_data
    
    # Final Fallback: Attempt any feasible single-tugboat assignment
    for tid in unassigned_tasks:
        t_idx = tid - 1
        if task_min_hp[t_idx] > max(tug_hp): continue # Skip if no single boat can do it
        
        for k in range(num_tugboats):
            if tug_hp[k] < task_min_hp[t_idx]: continue
            
            arrival = compute_arrival_time(k, tid)
            start = max(arrival, task_tw_lower[t_idx])
            ret_time = time_matrix.get(f"{tid}_{num_tasks + 1}", 0.0)
            
            if start <= task_tw_upper[t_idx] and start + task_duration[t_idx] + ret_time <= planning_horizon:
                # Check fuel one last time
                f_used = get_tugboat_fuel_used(k)
                f_req = (tug_beta[k] * tug_hp[k] * (arrival - get_tugboat_state(k)['current_time']) + 
                         tug_alpha[k] * tug_hp[k] * task_duration[t_idx] + 
                         tug_beta[k] * tug_hp[k] * ret_time)
                if f_used + f_req <= tug_fuel_cap[k]:
                    return AppendTaskOperator(k, tid, start), algorithm_data

    return None, algorithm_data