from src.problems.mtrsp.components import *
import math

def bottleneck_resolver_s7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal-Resource Bottleneck Resolver (TRBR).
    
    This heuristic identifies tasks that act as bottlenecks (high HP or tight windows) 
    and assigns them using an opportunity-cost-aware selection mechanism.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # 1. Identify Unassigned Tasks
    get_unassigned = problem_state.get('get_unassigned_tasks')
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # 2. Advanced Task Scoring (Bottleneck Identification)
    # Combines temporal urgency with resource intensity
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_intensity = task_min_hp[idx] / (sum(tug_hp) / num_tugboats)
        
        # Urgency: how close is the latest start time?
        # Difficulty: how many tugboats are likely needed?
        urgency = 1.0 / (task_tw_upper[idx] + 0.1)
        difficulty = hp_intensity * (1.0 / (window_width + 0.5))
        
        # Combined score: Higher is more critical
        score = urgency * 40.0 + difficulty * 60.0
        task_scores.append((tid, score))
    
    # Sort tasks by criticality descending
    task_scores.sort(key=lambda x: x[1], reverse=True)

    # 3. Tugboat State Evaluation
    tugboat_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tugboat_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_left': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 4. Assignment Logic
    for task_id, _ in task_scores:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Find feasible tugboats for this specific task
        candidates = []
        for ts in tugboat_states:
            move_key = f"{ts['loc']}_{task_id}"
            if move_key not in time_matrix: continue
            
            travel_t = time_matrix[move_key]
            arrival = ts['time'] + travel_t
            start_t = max(arrival, task_tw_lower[t_idx])
            
            # Basic Feasibility
            if start_t > task_tw_upper[t_idx]: continue
            
            return_key = f"{task_id}_{num_tasks + 1}"
            return_t = time_matrix.get(return_key, 0)
            if start_t + task_service_time[t_idx] + return_t > planning_horizon: continue
            
            # Fuel check
            f_travel = travel_t * tug_beta[ts['id']] * ts['hp']
            f_service = task_service_time[t_idx] * tug_alpha[ts['id']] * ts['hp']
            f_return = return_t * tug_beta[ts['id']] * ts['hp']
            if f_travel + f_service + f_return > ts['fuel_left']: continue
            
            # Opportunity Cost: How many other unassigned tasks can this tugboat reach?
            opp_count = 0
            for other_tid in unassigned_tasks:
                if other_tid == task_id: continue
                o_move = f"{task_id}_{other_tid}"
                if o_move in time_matrix and (start_t + task_service_time[t_idx] + time_matrix[o_move]) <= task_tw_upper[other_tid-1]:
                    opp_count += 1
            
            candidates.append({
                'id': ts['id'],
                'hp': ts['hp'],
                'start': start_t,
                'cost': f_travel + f_service,
                'opp_val': opp_count
            })
            
        if not candidates:
            continue
            
        # Sort candidates to prioritize:
        # 1. Earliest possible start (Temporal efficiency)
        # 2. Lower opportunity cost (Save versatile tugboats for later)
        # 3. Best HP fit (Minimize waste)
        candidates.sort(key=lambda x: (x['start'], x['opp_val'], -x['hp']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        
        # Greedy search for the best combination
        for c in candidates:
            selected_tugs.append(c)
            accumulated_hp += c['hp']
            
            if accumulated_hp >= req_hp:
                if len(selected_tugs) <= max_t:
                    # Found a group. Finalize synchronized start time.
                    actual_start = max(s['start'] for s in selected_tugs)
                    if actual_start <= task_tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=[s['id'] for s in selected_tugs],
                            task_id=task_id,
                            start_time=actual_start
                        ), algorithm_data
                break # Move to next task if this group failed constraints

    return None, algorithm_data