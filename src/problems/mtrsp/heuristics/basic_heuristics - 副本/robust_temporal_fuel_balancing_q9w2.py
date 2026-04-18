from src.problems.mtrsp.components import *
import math

def robust_temporal_fuel_balancing_q9w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Temporal and Fuel Balancing Heuristic.
    
    Improvements:
    - Feature Normalization: Scores are normalized within the candidate pool to ensure 
      balanced decision-making regardless of instance scale.
    - Soft Fuel Constraints: Replaces hard 93% limits with a continuous penalty function.
    - Slack-Based Prioritization: Focuses on 'opportunity cost' of delaying tasks.
    - Tie-breaking: Improved logic for selecting between similar tugboat combinations.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # Initialize or update iteration data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    completion_rate = len(assigned_tasks) / num_tasks

    # Calculate current tugboat states accurately
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        fuel = 0.0
        for tid in route:
            t_idx = tid - 1
            travel_key = f"{curr_loc}_{tid}"
            t_travel = time_matrix.get(travel_key, 0.0)
            fuel += tugboat_beta[k] * tugboat_hp[k] * t_travel
            
            s_time = current_solution.task_start_times[tid]
            fuel += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            curr_time = s_time + task_service_time[t_idx]
            curr_loc = tid
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc
        tugboat_fuel_used[k] = fuel

    def get_eval(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        m_tugs = task_max_tugs[t_idx]
        
        # 1. Identify feasible tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            travel_time = time_matrix.get(f"{tugboat_end_locations[k]}_{task_id}", 0.0)
            arrival = tugboat_end_times[k] + travel_time
            
            if arrival > task_tw_upper[t_idx]:
                continue
                
            # Basic fuel check (must at least return to depot)
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * travel_time
            return_fuel = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            total_needed = transit_fuel + service_fuel + return_fuel
            
            if tugboat_fuel_used[k] + total_needed > tugboat_fuel_cap[k]:
                continue
                
            candidates.append({
                'id': k,
                'arrival': arrival,
                'hp': tugboat_hp[k],
                'fuel_ratio': (tugboat_fuel_used[k] + total_needed) / tugboat_fuel_cap[k]
            })
            
        if not candidates:
            return None

        # 2. Find best combination (Heuristic search for HP requirement)
        # Sort by arrival time then by HP efficiency
        candidates.sort(key=lambda x: (x['arrival'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        # Greedy selection to satisfy HP
        for c in candidates:
            selected_tugs.append(c)
            current_hp += c['hp']
            latest_arrival = max(latest_arrival, c['arrival'])
            if current_hp >= req_hp:
                break
        
        if current_hp < req_hp or len(selected_tugs) > m_tugs:
            # Try sorting by HP descending to minimize tugboat count
            candidates.sort(key=lambda x: (-x['hp'], x['arrival']))
            selected_tugs = []
            current_hp = 0.0
            latest_arrival = 0.0
            for c in candidates:
                selected_tugs.append(c)
                current_hp += c['hp']
                latest_arrival = max(latest_arrival, c['arrival'])
                if current_hp >= req_hp:
                    break
            if current_hp < req_hp or len(selected_tugs) > m_tugs:
                return None

        actual_start = max(latest_arrival, task_tw_lower[t_idx])
        if actual_start + task_service_time[t_idx] > planning_horizon:
            return None
            
        # Scoring components
        slack = task_tw_upper[t_idx] - actual_start
        hp_waste = current_hp - req_hp
        avg_fuel_cons = sum(c['fuel_ratio'] for c in selected_tugs) / len(selected_tugs)
        
        return {
            'task_id': task_id,
            'tugboat_ids': [c['id'] for c in selected_tugs],
            'start_time': actual_start,
            'slack': slack,
            'hp_waste': hp_waste,
            'fuel_cons': avg_fuel_cons,
            'urgency': 1.0 / (task_tw_upper[t_idx] + 0.1)
        }

    # Evaluate all unassigned tasks
    evals = []
    for tid in unassigned_tasks:
        res = get_eval(tid)
        if res:
            evals.append(res)
            
    if not evals:
        return None, algorithm_data

    # Normalize scores for robust prioritization
    max_slack = max(e['slack'] for e in evals) + 0.01
    max_waste = max(e['hp_waste'] for e in evals) + 0.01
    max_urgency = max(e['urgency'] for e in evals) + 0.01

    for e in evals:
        # Lower slack is better (urgent)
        s1 = 1.0 - (e['slack'] / max_slack)
        # Lower waste is better
        s2 = 1.0 - (e['hp_waste'] / max_waste)
        # Higher fuel ratio is worse (prefer fresh tugs)
        s3 = 1.0 - e['fuel_cons']
        # Absolute urgency
        s4 = e['urgency'] / max_urgency
        
        # Dynamic weights based on completion
        if completion_rate < 0.4:
            e['final_score'] = s1 * 0.3 + s2 * 0.4 + s3 * 0.2 + s4 * 0.1
        else:
            e['final_score'] = s1 * 0.5 + s2 * 0.1 + s3 * 0.1 + s4 * 0.3

    # Select best task
    evals.sort(key=lambda x: -x['final_score'])
    best = evals[0]
    
    # Create operator
    t_ids = best['tugboat_ids']
    if len(t_ids) == 1:
        target_tugs = t_ids[0]
        target_pos = len(current_solution.routes[target_tugs])
    else:
        target_tugs = t_ids
        target_pos = [len(current_solution.routes[k]) for k in t_ids]

    # Use Append if possible for logic simplicity, otherwise Insert at end
    # Both are functionally equivalent here since we target the end of the route
    operator = AppendTaskOperator(
        tugboat_ids=target_tugs,
        task_id=best['task_id'],
        start_time=best['start_time']
    )
    
    return operator, algorithm_data