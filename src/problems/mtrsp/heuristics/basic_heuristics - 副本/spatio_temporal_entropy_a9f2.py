from src.problems.mtrsp.components import *
import math

def spatio_temporal_entropy_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal-Spatial Entropy-based Assignment (TSEA).
    
    Strategy:
    1. Task Priority: Uses 'Entropy' (Spatio-temporal density) to identify tasks that 
       block the most future options.
    2. Tugboat Selection: Minimizes 'Opportunity Cost' - the number of future feasible 
       tasks lost by a tugboat if it takes the current assignment.
    3. HP Synergies: Refines combinations to minimize HP waste while preserving 
       high-HP tugboats for tasks with high min_horsepower requirements.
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
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # Initialize algorithm data for persistence
    if 'high_hp_threshold' not in algorithm_data:
        algorithm_data['high_hp_threshold'] = sum(tug_hp) / num_tugboats
        algorithm_data['processed_tasks'] = 0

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
            'hp': tug_hp[k]
        })

    # 2. Task Entropy Scoring (Identify bottleneck tasks)
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        # Temporal Window Tightness
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        
        # Spatial Reachability (How many tugboats can reach it?)
        reach_count = 0
        for ts in tug_states:
            move_key = f"{ts['loc']}_{tid}"
            if move_key in time_matrix:
                if ts['time'] + time_matrix[move_key] <= task_tw_upper[idx]:
                    reach_count += 1
        
        # Entropy = 1 / (Window * Reachability)
        # Higher score = more critical task
        entropy = 100.0 / ((window_width + 0.5) * (reach_count + 0.5))
        
        # Difficulty multiplier for HP
        hp_difficulty = task_min_hp[idx] / algorithm_data['high_hp_threshold']
        
        task_scores.append((tid, entropy * (1 + hp_difficulty)))

    # Sort tasks by entropy descending
    task_scores.sort(key=lambda x: x[1], reverse=True)

    # 3. Evaluate Assignments using Opportunity Cost
    for tid, _ in task_scores:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        candidates = []
        for ts in tug_states:
            move_key = f"{ts['loc']}_{tid}"
            if move_key not in time_matrix: continue
            
            arr_time = ts['time'] + time_matrix[move_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # Basic Feasibility
            if start_time > task_tw_upper[t_idx]: continue
            
            end_time = start_time + task_service_time[t_idx]
            ret_key = f"{tid}_{num_tasks + 1}"
            if end_time + time_matrix.get(ret_key, 0) > planning_horizon: continue
            
            # Fuel check (approximate)
            fuel_rate = problem_state['tugboat_alpha'][ts['id']] * ts['hp']
            if fuel_rate * task_service_time[t_idx] > ts['fuel_rem']: continue

            # Opportunity Cost: How many other unassigned tasks can THIS tugboat reach?
            # We want to use tugboats that have fewer future options for this specific task.
            future_options = 0
            for other_tid in unassigned_tasks:
                if other_tid == tid: continue
                ot_idx = other_tid - 1
                o_move_key = f"{tid}_{other_tid}"
                if o_move_key in time_matrix:
                    if end_time + time_matrix[o_move_key] <= task_tw_upper[ot_idx]:
                        future_options += 1
            
            candidates.append({
                'id': ts['id'],
                'hp': ts['hp'],
                'start_time': start_time,
                'opp_cost': future_options,
                'fuel_eff': (problem_state['tugboat_beta'][ts['id']] * time_matrix[move_key] * ts['hp'])
            })

        if not candidates:
            continue

        # 4. Grouping Logic: Solve for best combination
        # Sort by opportunity cost (ascending) and then by HP efficiency
        candidates.sort(key=lambda x: (x['opp_cost'], x['hp']))
        
        selected_tugs = []
        current_hp = 0
        
        # Try to build a group
        for cand in candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_t:
                    # Found a valid group
                    final_start = max(c['start_time'] for c in selected_tugs)
                    
                    # Double check time window with synchronized start
                    if final_start <= task_tw_upper[t_idx]:
                        algorithm_data['processed_tasks'] += 1
                        return AppendTaskOperator(
                            tugboat_ids=[c['id'] for c in selected_tugs],
                            task_id=tid,
                            start_time=final_start
                        ), algorithm_data
                else:
                    # If too many tugs, try removing the lowest HP one to see if we can still satisfy HP
                    selected_tugs.sort(key=lambda x: x['hp'])
                    while len(selected_tugs) > max_t or (current_hp - selected_tugs[0]['hp'] >= req_hp):
                        removed = selected_tugs.pop(0)
                        current_hp -= removed['hp']
                        if current_hp < req_hp: # backtrack
                            selected_tugs.insert(0, removed)
                            current_hp += removed['hp']
                            break
                        if len(selected_tugs) <= max_t:
                            break
                    
                    if len(selected_tugs) <= max_t and current_hp >= req_hp:
                        final_start = max(c['start_time'] for c in selected_tugs)
                        if final_start <= task_tw_upper[t_idx]:
                            return AppendTaskOperator(
                                tugboat_ids=[c['id'] for c in selected_tugs],
                                task_id=tid,
                                start_time=final_start
                            ), algorithm_data
                    break

    return None, algorithm_data