from src.problems.mtrsp.components import *
import numpy as np

def robust_efficiency_scheduler_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    A robust scheduler that prioritizes tasks by window tightness and horsepower difficulty
    while strictly enforcing fuel capacity and planning horizon constraints.
    """
    
    # 1. Extract State and Helpers
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    
    # Task Parameters (0-indexed access)
    tw_l = problem_state['task_time_window_lower']
    tw_u = problem_state['task_time_window_upper']
    t_dur = problem_state['task_service_time']
    t_hp_req = problem_state['task_min_horsepower']
    t_max_k = problem_state['task_max_tugs']
    
    # Tugboat Parameters
    k_hp = problem_state['tugboat_horsepower']
    k_fuel_max = problem_state['tugboat_fuel_capacity']
    k_alpha = problem_state['tugboat_alpha']
    k_beta = problem_state['tugboat_beta']

    # 2. Score Tasks: Priority to tight windows and high HP requirements
    scored_tasks = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_width = tw_u[idx] - tw_l[idx]
        # Urgency: Earlier start and tighter window
        urgency = tw_l[idx] + 0.5 * window_width
        # Difficulty: Ratio of required HP to total fleet HP
        difficulty = t_hp_req[idx] / sum(k_hp)
        scored_tasks.append((tid, urgency + difficulty))
    
    scored_tasks.sort(key=lambda x: x[1])

    # 3. Evaluate Task feasibility for Tugboat Groups
    for task_id, _ in scored_tasks:
        t_idx = task_id - 1
        
        # Identify viable tugboats for this specific task
        candidates = []
        for k in range(num_tugboats):
            state = get_tugboat_state(k)
            arrival_time = compute_arrival_time(k, task_id)
            
            # Basic Time Window Feasibility
            if arrival_time > tw_u[t_idx]:
                continue
                
            # Estimated start (might be delayed by other tugboats in group)
            possible_start = max(arrival_time, tw_l[t_idx])
            
            # Fuel Check: Current + Travel to Task + Service + Return to Depot
            current_fuel = get_tugboat_fuel_used(k)
            
            # Travel to task
            dist_key = f"{state['current_location']}_{task_id}"
            travel_time = time_matrix.get(dist_key, 0.0)
            fuel_to_task = k_beta[k] * k_hp[k] * travel_time
            
            # Service
            fuel_service = k_alpha[k] * k_hp[k] * t_dur[t_idx]
            
            # Return to depot (Safety check to ensure tugboat can always return)
            return_key = f"{task_id}_{num_tasks + 1}"
            return_time = time_matrix.get(return_key, 0.0)
            fuel_return = k_beta[k] * k_hp[k] * return_time
            
            total_estimated_fuel = current_fuel + fuel_to_task + fuel_service + fuel_return
            
            if total_estimated_fuel <= k_fuel_max[k]:
                # Efficiency score: prioritize low fuel consumption and early arrival
                eff_score = (k_beta[k] * k_hp[k]) + (k_alpha[k] * k_hp[k])
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'fuel_needed_pre_return': fuel_to_task + fuel_service,
                    'return_fuel': fuel_return,
                    'return_time': return_time,
                    'score': eff_score
                })
        
        # Sort candidates by arrival time then efficiency
        candidates.sort(key=lambda x: (x['arrival'], x['score']))
        
        # 4. Greedy Group Selection
        selected_ks = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            selected_ks.append(cand['id'])
            current_hp += k_hp[cand['id']]
            max_arrival = max(max_arrival, cand['arrival'])
            
            if current_hp >= t_hp_req[t_idx]:
                if len(selected_ks) <= t_max_k[t_idx]:
                    # Final feasibility check for the whole group
                    actual_start = max(max_arrival, tw_l[t_idx])
                    finish_time = actual_start + t_dur[t_idx]
                    
                    # Check if all tugboats in group can finish and return within horizon
                    group_feasible = True
                    if actual_start > tw_u[t_idx]:
                        group_feasible = False
                    
                    for k_id in selected_ks:
                        # Find the specific candidate data for this k_id
                        c_data = next(c for c in candidates if c['id'] == k_id)
                        # Time horizon check
                        if finish_time + c_data['return_time'] > horizon:
                            group_feasible = False
                            break
                        # Re-verify fuel with the synchronized start time (idling not modeled, but safety first)
                        if get_tugboat_fuel_used(k_id) + c_data['fuel_needed_pre_return'] + c_data['return_fuel'] > k_fuel_max[k_id]:
                            group_feasible = False
                            break
                    
                    if group_feasible:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ks,
                            task_id=task_id,
                            start_time=actual_start
                        ), algorithm_data
                
                # If we reached HP but group was infeasible or exceeded max tugs, 
                # we don't just break; we continue to try other combinations
                selected_ks = []
                current_hp = 0.0
                max_arrival = 0.0

    return None, algorithm_data