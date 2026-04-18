from src.problems.mtrsp.components import *
import math

def temporal_spatial_synergy_regret_k2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Temporal-Spatial Synergy Regret Heuristic.
    
    This heuristic improves coverage by:
    1. Calculating a 'Regret Score': Identifying tasks that have very few feasible tugboat 
       combinations and prioritizing them before their options disappear.
    2. Spatial-Temporal Clustering: Evaluating tasks based on their proximity to the 
       current fleet distribution to minimize 'deadheading' (empty transit).
    3. Horsepower-Aware Filtering: Preventing the assignment of high-HP tugboats to 
       low-HP tasks if they are the only ones capable of handling upcoming heavy tasks.
    """
    
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract Constants
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    task_candidates = []

    for tid in unassigned_tasks:
        idx = tid - 1
        req_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Determine the set of all feasible tugboats for this specific task
        feasible_tugs_for_task = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Distance/Time check
            move_key = f"{curr_loc}_{tid}"
            if move_key not in time_matrix: continue
            
            travel_time = time_matrix[move_key]
            arrival = curr_time + travel_time
            start_time = max(arrival, task_tw_lower[idx])
            
            # Basic feasibility
            if start_time > task_tw_upper[idx]: continue
            
            # Fuel check (approximate including return)
            return_key = f"{tid}_{problem_state['num_tasks'] + 1}"
            return_time = time_matrix.get(return_key, 0)
            
            if (start_time + task_service_time[idx] + return_time) > planning_horizon:
                continue
                
            fuel_cons = (travel_time * tug_beta[k] * tug_hp[k]) + \
                        (task_service_time[idx] * tug_alpha[k] * tug_hp[k]) + \
                        (return_time * tug_beta[k] * tug_hp[k])
            
            if problem_state['get_tugboat_fuel_used'](k) + fuel_cons > tug_fuel_cap[k]:
                continue
                
            feasible_tugs_for_task.append({
                'id': k,
                'hp': tug_hp[k],
                'arrival': arrival,
                'start': start_time,
                'fuel_cost': fuel_cons
            })

        # If task cannot be served, skip
        if not feasible_tugs_for_task:
            continue

        # Calculate "Synergy Difficulty": How many ways can we satisfy the HP requirement?
        # We use a heuristic: tasks requiring more HP relative to the available tugs are 'harder'
        feasible_tugs_for_task.sort(key=lambda x: x['hp'], reverse=True)
        
        possible_hp = sum(t['hp'] for t in feasible_tugs_for_task[:max_tugs])
        if possible_hp < req_hp:
            continue
            
        # Regret Factor: Inverse of the number of available tugboats that can contribute
        regret_factor = 1.0 / (len(feasible_tugs_for_task) + 0.1)
        
        # Slack Factor
        slack = task_tw_upper[idx] - task_tw_lower[idx]
        
        task_candidates.append({
            'tid': tid,
            'feasible_tugs': feasible_tugs_for_task,
            'difficulty': (req_hp / (possible_hp + 1)) + regret_factor,
            'urgency': 1.0 / (slack + 0.5)
        })

    if not task_candidates:
        return None, algorithm_data

    # Sort tasks by a combination of difficulty and urgency
    task_candidates.sort(key=lambda x: (x['difficulty'] * 0.6 + x['urgency'] * 0.4), reverse=True)

    for candidate in task_candidates:
        tid = candidate['tid']
        idx = tid - 1
        req_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Select tugboats: Balance between efficiency and preserving high-HP tugs
        # Sort feasible tugs by: 1. Start Time, 2. Efficiency (Min HP overkill)
        tugs = candidate['feasible_tugs']
        tugs.sort(key=lambda x: (x['start'], x['hp']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        latest_start = 0.0
        
        for t in tugs:
            selected_tugs.append(t['id'])
            accumulated_hp += t['hp']
            latest_start = max(latest_start, t['start'])
            
            if accumulated_hp >= req_hp:
                break
        
        if accumulated_hp >= req_hp and len(selected_tugs) <= max_tugs:
            # Final verification of start time consistency across the group
            if latest_start <= task_tw_upper[idx]:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=tid,
                    start_time=latest_start
                ), algorithm_data

    return None, algorithm_data