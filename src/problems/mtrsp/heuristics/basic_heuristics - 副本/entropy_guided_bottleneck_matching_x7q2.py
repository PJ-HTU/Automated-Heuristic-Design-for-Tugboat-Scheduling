from src.problems.mtrsp.components import *
import math
import random

def entropy_guided_bottleneck_matching_x7q2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Entropy-Guided Bottleneck Matching (EGBM) Heuristic.
    
    Strategy:
    1. Resource Entropy: Prioritizes tasks with the fewest feasible tugboat combinations.
    2. Bottleneck Utility: Evaluates tugboats based on their 'uniqueness' (HP/Fuel) to preserve critical assets.
    3. Trajectory Deviation: Minimizes the spatio-temporal detour relative to a direct depot return.
    4. Pressure-Adaptive Collaboration: Adjusts multi-tugboat assignment logic based on global HP demand.
    """
    
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Instance Statistics
    avg_tw_width = problem_state.get('avg_time_window_width', 2.0)
    total_req_hp = sum(task_min_hp[t-1] for t in unassigned_tasks)
    
    # 1. Update Tugboat States
    tug_states = []
    total_avail_hp = 0.0
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        rem_fuel = tug_fuel_cap[k] - fuel_used
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'rem_fuel': rem_fuel,
            'hp': tug_hp[k]
        })
        if rem_fuel > 0.1 * tug_fuel_cap[k]:
            total_avail_hp += tug_hp[k]

    # Global Resource Pressure
    hp_pressure = total_req_hp / (total_avail_hp + 0.1)
    
    # 2. Evaluate Task Feasibility and Entropy
    task_candidates = []
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        feasible_tugs = []
        
        for k_state in tug_states:
            k = k_state['id']
            # Time check
            arrival = k_state['time'] + time_matrix.get(f"{k_state['loc']}_{task_id}", 0.0)
            start_time = max(arrival, task_tw_lower[t_idx])
            finish_time = start_time + task_durations[t_idx]
            to_depot_time = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            if start_time > task_tw_upper[t_idx] or finish_time + to_depot_time > planning_horizon:
                continue
                
            # Fuel check
            travel_fuel = time_matrix.get(f"{k_state['loc']}_{task_id}", 0.0) * tug_beta[k] * tug_hp[k]
            service_fuel = task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
            return_fuel = to_depot_time * tug_beta[k] * tug_hp[k]
            
            if travel_fuel + service_fuel + return_fuel > k_state['rem_fuel']:
                continue
                
            # Calculate local compatibility score
            wait_time = max(0, task_tw_lower[t_idx] - arrival)
            detour_cost = (time_matrix.get(f"{k_state['loc']}_{task_id}", 0.0) + to_depot_time) / (time_matrix.get(f"{k_state['loc']}_{num_tasks+1}", 0.0) + 0.1)
            
            feasible_tugs.append({
                'id': k,
                'arrival': arrival,
                'start': start_time,
                'score': detour_cost + (wait_time / avg_tw_width) + (tug_hp[k] / task_min_hp[t_idx] * 0.5)
            })
            
        if not feasible_tugs:
            continue
            
        # Entropy: Inverse of number of feasible tugboats (High priority if few tugs can do it)
        entropy_score = 1.0 / (len(feasible_tugs) + 0.5)
        
        # 3. Best Tugboat Selection for this Task
        feasible_tugs.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft['id'])
            current_hp += tug_hp[ft['id']]
            latest_start = max(latest_start, ft['start'])
            if current_hp >= task_min_hp[t_idx] or len(selected_tugs) >= task_max_tugs[t_idx]:
                break
                
        if current_hp >= task_min_hp[t_idx]:
            # Global desirability: higher is better
            # Combines entropy (urgency), HP efficiency, and global pressure
            hp_efficiency = task_min_hp[t_idx] / current_hp
            urgency = (task_tw_upper[t_idx] - latest_start) / avg_tw_width
            
            desirability = (entropy_score * 5.0) + (hp_efficiency * 2.0) - (urgency * 0.5) + (hp_pressure * 1.5)
            
            task_candidates.append({
                'task_id': task_id,
                'tugs': selected_tugs,
                'start_time': latest_start,
                'desirability': desirability
            })

    if not task_candidates:
        return None, algorithm_data

    # 4. Pick best task based on desirability
    task_candidates.sort(key=lambda x: x['desirability'], reverse=True)
    best = task_candidates[0]
    
    # 5. Generate Operator
    operator = AppendTaskOperator(
        tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    )
    
    # Update algorithm data for persistence
    algorithm_data['last_hp_pressure'] = hp_pressure
    algorithm_data['processed_count'] = algorithm_data.get('processed_count', 0) + 1
    
    return operator, algorithm_data