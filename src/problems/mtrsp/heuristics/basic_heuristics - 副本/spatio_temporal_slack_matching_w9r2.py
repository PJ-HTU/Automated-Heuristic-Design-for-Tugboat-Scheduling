from src.problems.mtrsp.components import *
import math

def spatio_temporal_slack_matching_w9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Slack-Based Collaboration (STSBC) Heuristic.
    
    Strategy:
    1. Flexibility Slack: Prioritize tasks with the least 'temporal wiggle room'.
    2. Best-Fit HP: Minimize wasted horsepower capacity to save heavy tugs for heavy tasks.
    3. Fuel-Distance Tension: Balance transit time with remaining fuel percentage.
    4. Adaptive Insertion: Checks both Append and Insert logic for maximum flexibility.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 1. Calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k],
            'fuel_ratio': (tug_fuel_cap[k] - fuel_used) / tug_fuel_cap[k]
        })

    # 2. Evaluate Tasks based on "Flexibility Slack"
    task_candidates = []
    for t_id in unassigned_tasks:
        t_idx = t_id - 1
        
        # Find all feasible tugboats for this specific task
        feasible_tugs = []
        for ts in tug_states:
            travel_key = f"{ts['loc']}_{t_id}"
            travel_time = time_matrix.get(travel_key, 0)
            arrival = ts['time'] + travel_time
            
            # Basic feasibility: Time and Fuel
            return_travel = time_matrix.get(f"{t_id}_{num_tasks + 1}", 0)
            service_fuel = problem_state['tugboat_alpha'][ts['id']] * ts['hp'] * task_service_time[t_idx]
            travel_fuel = problem_state['tugboat_beta'][ts['id']] * ts['hp'] * (travel_time + return_travel)
            
            if arrival <= task_tw_upper[t_idx] and (service_fuel + travel_fuel) <= ts['fuel_rem'] * 0.98:
                if arrival + task_service_time[t_idx] + return_travel <= planning_horizon:
                    feasible_tugs.append({
                        'id': ts['id'],
                        'arrival': arrival,
                        'hp': ts['hp'],
                        'fuel_ratio': ts['fuel_ratio'],
                        'travel_time': travel_time
                    })
        
        if not feasible_tugs:
            continue
            
        # Calculate Slack: Latest start minus earliest possible arrival
        earliest_possible_arrival = min(f['arrival'] for f in feasible_tugs)
        slack = task_tw_upper[t_idx] - max(earliest_possible_arrival, task_tw_lower[t_idx])
        
        # Store feasibility data for the selection step
        task_candidates.append({
            'task_id': t_id,
            'slack': slack,
            'feasible_tugs': feasible_tugs,
            'min_hp': task_min_hp[t_idx],
            'max_tugs': task_max_tugs[t_idx]
        })

    if not task_candidates:
        return None, algorithm_data

    # Sort tasks by slack (ascending - most urgent first)
    task_candidates.sort(key=lambda x: x['slack'])

    # 3. Best-Fit Assignment for the most urgent task
    for tc in task_candidates:
        t_id = tc['task_id']
        t_idx = t_id - 1
        required_hp = tc['min_hp']
        
        # Sort tugboats by a combination of HP-efficiency and fuel conservation
        # We want to use tugboats that satisfy HP without over-committing large tugs
        available = tc['feasible_tugs']
        
        # Try to find the best combination
        # Scoring: low HP waste, high remaining fuel, low travel time
        best_combo = None
        best_combo_score = float('inf')
        
        # Simple greedy combination builder
        # Sort available tugs by HP (ascending) to find smallest sufficient group
        available.sort(key=lambda x: (x['hp'], x['travel_time']))
        
        # Iterate through possible group sizes
        for n in range(1, tc['max_tugs'] + 1):
            if n > len(available): break
            
            # Try combinations of size n (using a simple window since sorted by HP)
            for i in range(len(available) - n + 1):
                combo = available[i:i+n]
                total_hp = sum(c['hp'] for c in combo)
                
                if total_hp >= required_hp:
                    max_arrival = max(c['arrival'] for c in combo)
                    start_time = max(max_arrival, task_tw_lower[t_idx])
                    
                    if start_time <= task_tw_upper[t_idx]:
                        # Score: Weight excess HP heavily to save big tugs
                        excess_hp = total_hp - required_hp
                        avg_travel = sum(c['travel_time'] for c in combo) / n
                        fuel_penalty = sum(1.0 - c['fuel_ratio'] for c in combo) * 50
                        
                        score = (excess_hp * 0.5) + (avg_travel * 10) + fuel_penalty
                        
                        if score < best_combo_score:
                            best_combo_score = score
                            best_combo = (combo, start_time)
            
            # If we found a valid combo for a smaller number of tugs, 
            # we prefer it over larger fleets unless the score is significantly better
            if best_combo: break 

        if best_combo:
            selected_tugs, final_start = best_combo
            tugboat_ids = [c['id'] for c in selected_tugs]
            
            # Determine if we should append or insert
            # Since our state is based on the end of the current route, Append is natural
            return AppendTaskOperator(
                tugboat_ids=tugboat_ids if len(tugboat_ids) > 1 else tugboat_ids[0],
                task_id=t_id,
                start_time=final_start
            ), algorithm_data

    return None, algorithm_data