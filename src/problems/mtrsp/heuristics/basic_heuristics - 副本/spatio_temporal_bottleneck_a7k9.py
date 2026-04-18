from src.problems.mtrsp.components import *
import math

def spatio_temporal_bottleneck_a7k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck-Aware Heuristic (STBAH).
    
    This heuristic identifies tasks that reside in high-competition windows and 
    assigns tugboats based on an 'Opportunity Cost' logic to preserve versatile 
    vessels for harder future tasks.
    """
    
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Parameter Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # 2. Identify Spatio-Temporal Bottlenecks
    # Calculate how many tasks overlap in time with each task to find 'congested' periods
    task_density = {}
    for t1 in unassigned_tasks:
        count = 0
        t1_idx = t1 - 1
        for t2 in unassigned_tasks:
            t2_idx = t2 - 1
            # Check if time windows overlap
            if not (task_tw_upper[t1_idx] < task_tw_lower[t2_idx] or task_tw_lower[t1_idx] > task_tw_upper[t2_idx]):
                count += 1
        task_density[t1] = count

    # 3. Tugboat Versatility Assessment (Opportunity Cost)
    # A tugboat is 'versatile' if it can feasibly reach many unassigned tasks.
    tugboat_versatility = [0] * num_tugboats
    tugboat_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        tugboat_states.append(state)
        curr_loc = state['current_location']
        curr_time = state['current_time']
        
        for tid in unassigned_tasks:
            t_idx = tid - 1
            move_key = f"{curr_loc}_{tid}"
            if move_key in time_matrix:
                arrival = curr_time + time_matrix[move_key]
                if arrival <= task_tw_upper[t_idx]:
                    tugboat_versatility[k] += 1

    # 4. Task Selection Scoring
    # Priority = Density / (Slack + 1) * (HP_Req / Avg_HP)
    scored_tasks = []
    for tid in unassigned_tasks:
        idx = tid - 1
        slack = max(task_tw_upper[idx] - task_tw_lower[idx], 0.5)
        density = task_density[tid]
        hp_factor = task_min_hp[idx] / (sum(tugboat_hp)/num_tugboats)
        
        # High density and low slack tasks are prioritized
        priority_score = (density * hp_factor) / math.sqrt(slack)
        scored_tasks.append((tid, priority_score))
    
    scored_tasks.sort(key=lambda x: x[1], reverse=True)

    # 5. Assignment Logic with Opportunity Cost
    for task_id, _ in scored_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        feasible_tugs = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            # Time and Location
            move_key = f"{state['current_location']}_{task_id}"
            if move_key not in time_matrix: continue
            
            arrival = state['current_time'] + time_matrix[move_key]
            start_time = max(arrival, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]: continue
            
            # Planning horizon and return path
            return_key = f"{task_id}_{num_tasks + 1}"
            if start_time + task_service_time[t_idx] + time_matrix.get(return_key, 0) > planning_horizon:
                continue
            
            # Fuel
            fuel_used = problem_state['get_tugboat_fuel_used'](k)
            travel_fuel = time_matrix[move_key] * problem_state['tugboat_beta'][k] * tugboat_hp[k]
            service_fuel = task_service_time[t_idx] * problem_state['tugboat_alpha'][k] * tugboat_hp[k]
            return_fuel = time_matrix.get(return_key, 0) * problem_state['tugboat_beta'][k] * tugboat_hp[k]
            
            if fuel_used + travel_fuel + service_fuel + return_fuel > tug_fuel_cap[k]:
                continue
                
            # Score tugboat: prefer low 'versatility' to save flexible tugs for later
            # and minimize 'HP overkill'
            hp_overkill = max(tugboat_hp[k] - req_hp, 0)
            tug_score = (tugboat_versatility[k] * 10.0) + (hp_overkill / 1000.0) + (start_time * 2.0)
            
            feasible_tugs.append({
                'id': k,
                'score': tug_score,
                'ready': start_time,
                'hp': tugboat_hp[k]
            })
            
        if not feasible_tugs:
            continue
            
        # Sort by tug_score (ascending - use the least 'costly' tugboat)
        feasible_tugs.sort(key=lambda x: x['score'])
        
        selected_group = []
        accumulated_hp = 0
        
        for tug in feasible_tugs:
            selected_group.append(tug)
            accumulated_hp += tug['hp']
            if accumulated_hp >= req_hp:
                break
        
        if accumulated_hp >= req_hp and len(selected_group) <= max_tugs:
            final_start = max(t['ready'] for t in selected_group)
            if final_start <= task_tw_upper[t_idx]:
                return AppendTaskOperator(
                    tugboat_ids=[t['id'] for t in selected_group],
                    task_id=task_id,
                    start_time=final_start
                ), algorithm_data

    return None, algorithm_data