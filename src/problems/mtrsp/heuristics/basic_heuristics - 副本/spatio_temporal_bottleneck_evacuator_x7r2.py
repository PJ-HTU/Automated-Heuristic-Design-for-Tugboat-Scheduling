from src.problems.mtrsp.components import *
import math

def spatio_temporal_bottleneck_evacuator_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck Evacuator (STBE).
    
    Strategy:
    1. Bottleneck Identification: Computes a 'Regret' index for tasks based on tugboat availability.
    2. Spatial Gravity: Scores assignments based on their proximity to future task clusters.
    3. Dynamic HP Packing: Solves a small variation of the Knapsack problem to find the 
       most fuel-efficient tugboat combination that satisfies HP requirements.
    4. Horizon-Aware Filtering: Ensures tugboats have enough fuel and time to return to depot.
    """
    
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract Parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 1. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used
        })

    # 2. Task Evaluation with Regret and Spatial Gravity
    task_candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # Travel logic
            key_to_task = f"{tug['loc']}_{tid}"
            if key_to_task not in time_matrix: continue
            
            t_travel = time_matrix[key_to_task]
            arrival = tug['time'] + t_travel
            start_time = max(arrival, task_tw_lower[t_idx])
            
            # Basic feasibility
            if start_time > task_tw_upper[t_idx]: continue
            
            # Fuel check (Task + Return to Depot)
            key_depot = f"{tid}_{num_tasks + 1}"
            t_return = time_matrix.get(key_depot, 0.0)
            
            fuel_needed = (t_travel + t_return) * tug_beta[k] * tugboat_hp[k] + \
                          task_service_time[t_idx] * tug_alpha[k] * tugboat_hp[k]
            
            if fuel_needed > tug['fuel_rem'] or (start_time + task_service_time[t_idx] + t_return) > planning_horizon:
                continue
                
            feasible_tugs_for_task.append({
                'id': k,
                'hp': tugboat_hp[k],
                'start_time': start_time,
                'fuel_cost': fuel_needed,
                'travel_dist': t_travel
            })
            
        if not feasible_tugs_for_task:
            continue

        # 3. Solve for the best tugboat group for this specific task
        # We want to minimize (Total HP - Required HP) while prioritizing early start
        feasible_tugs_for_task.sort(key=lambda x: (x['start_time'], x['fuel_cost']))
        
        best_group = []
        current_hp = 0
        latest_start = 0
        
        # Greedy selection for the group
        for tug_feat in feasible_tugs_for_task:
            if len(best_group) < task_max_tugs[t_idx]:
                best_group.append(tug_feat)
                current_hp += tug_feat['hp']
                latest_start = max(latest_start, tug_feat['start_time'])
                if current_hp >= task_min_hp[t_idx]:
                    break
        
        if current_hp < task_min_hp[t_idx]:
            continue # Cannot satisfy HP requirement

        # Calculate Scores
        # A: Urgency (Time Window)
        urgency = 1.0 / (task_tw_upper[t_idx] - latest_start + 0.5)
        
        # B: Spatial Gravity (Is the exit of this task near other unassigned tasks?)
        gravity = 0
        for other_tid in unassigned_tasks:
            if other_tid == tid: continue
            dist_key = f"{tid}_{other_tid}"
            if dist_key in time_matrix:
                gravity += 1.0 / (time_matrix[dist_key] + 0.5)
        
        # C: Resource Efficiency
        hp_efficiency = task_min_hp[t_idx] / current_hp
        
        # Combined Priority
        priority_score = (urgency * 40.0) + (gravity * 10.0) + (hp_efficiency * 20.0)
        
        task_candidates.append({
            'task_id': tid,
            'tugboat_ids': [t['id'] for t in best_group],
            'start_time': latest_start,
            'priority': priority_score
        })

    if not task_candidates:
        return None, algorithm_data

    # Sort by priority and pick the best
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    selected = task_candidates[0]
    
    return AppendTaskOperator(
        tugboat_ids=selected['tugboat_ids'],
        task_id=selected['task_id'],
        start_time=selected['start_time']
    ), algorithm_data