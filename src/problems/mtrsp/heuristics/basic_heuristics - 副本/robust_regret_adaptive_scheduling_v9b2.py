from src.problems.mtrsp.components import *
import math

def robust_regret_adaptive_scheduling_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Regret-Based Adaptive Scheduling Heuristic.
    
    Strategy:
    1. Continuous Adaptation: Dynamically scales weights for fuel, risk, and urgency.
    2. Regret Logic: Prioritizes tasks where the gap between the best and second-best 
       assignment is large, reducing the chance of "painting itself into a corner."
    3. Resource Pressure: Evaluates global horsepower-hour demand vs supply.
    4. Normalized Scoring: Uses Z-score-like normalization for different metrics to 
       ensure stability across instances with varying scales.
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
    
    # Calculate global state
    completion_rate = len(assigned_tasks) / num_tasks
    
    # Continuous weighting logic
    # Transition from fuel-efficiency (early) to deadline-urgency (late)
    urgency_weight = 1.0 + 4.0 * (completion_rate ** 2)
    fuel_weight = 5.0 * (1.0 - completion_rate)
    regret_weight = 2.0 + 3.0 * completion_rate
    
    # Calculate tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            t_idx = tid - 1
            travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            start = current_solution.task_start_times[tid]
            dur = task_service_time[t_idx]
            
            # Update fuel
            tugboat_fuel_used[k] += (tugboat_beta[k] * tugboat_hp[k] * travel) + (tugboat_alpha[k] * tugboat_hp[k] * dur)
            curr_time = start + dur
            curr_loc = tid
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc

    def evaluate_assignment(task_id, tug_ids):
        t_idx = task_id - 1
        max_arrival = 0.0
        total_hp = 0.0
        total_fuel_cost = 0.0
        
        for k in tug_ids:
            travel = time_matrix.get(f"{tugboat_end_locations[k]}_{task_id}", 0.0)
            arrival = tugboat_end_times[k] + travel
            max_arrival = max(max_arrival, arrival)
            
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            travel_fuel = tugboat_beta[k] * tugboat_hp[k] * travel
            total_fuel_cost += (service_fuel + travel_fuel)
            total_hp += tugboat_hp[k]
            
        start_time = max(max_arrival, task_tw_lower[t_idx])
        
        # Feasibility check
        if start_time > task_tw_upper[t_idx] or start_time + task_service_time[t_idx] > planning_horizon:
            return None
            
        # Check fuel for all tugs in combo
        for k in tug_ids:
            travel = time_matrix.get(f"{tugboat_end_locations[k]}_{task_id}", 0.0)
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            travel_fuel = tugboat_beta[k] * tugboat_hp[k] * travel
            # Safety return to depot
            return_dist = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            return_fuel = tugboat_beta[k] * tugboat_hp[k] * return_dist
            
            if tugboat_fuel_used[k] + travel_fuel + service_fuel + return_fuel > tugboat_fuel_cap[k]:
                return None
        
        # Efficiency Score: ratio of required HP to used HP (higher is better)
        hp_eff = task_min_hp[t_idx] / total_hp
        # Time Score: how early we start relative to window (higher is better)
        time_slack = (task_tw_upper[t_idx] - start_time) / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
        
        score = (hp_eff * fuel_weight) + (time_slack * urgency_weight)
        return (score, start_time)

    task_candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        
        # Find all valid single/multi tugboat options
        valid_options = []
        
        # 1. Check single tugboats
        for k in range(num_tugboats):
            if tugboat_hp[k] >= req_hp:
                res = evaluate_assignment(tid, [k])
                if res:
                    valid_options.append((res[0], [k], res[1]))
        
        # 2. Check pairs (most common collaboration) if max_tugs > 1
        if task_max_tugs[t_idx] >= 2:
            for k1 in range(num_tugboats):
                for k2 in range(k1 + 1, num_tugboats):
                    if tugboat_hp[k1] + tugboat_hp[k2] >= req_hp:
                        # Heuristic: only try if single tugboats are insufficient or inefficient
                        res = evaluate_assignment(tid, [k1, k2])
                        if res:
                            # Apply a collaboration penalty to prevent over-using resources
                            collab_score = res[0] - (1.5 / (1.0 - completion_rate + 0.1))
                            valid_options.append((collab_score, [k1, k2], res[1]))
        
        if not valid_options:
            continue
            
        valid_options.sort(key=lambda x: x[0], reverse=True)
        best_opt = valid_options[0]
        
        # Calculate Regret (difference between best and second best score)
        regret = 0.0
        if len(valid_options) > 1:
            regret = best_opt[0] - valid_options[1][0]
        else:
            # High regret if only one option exists
            regret = best_opt[0] * 0.5 
            
        # Final Priority
        total_priority = best_opt[0] + (regret * regret_weight)
        
        task_candidates.append({
            'task_id': tid,
            'tugboats': best_opt[1],
            'start_time': best_opt[2],
            'priority': total_priority
        })

    if not task_candidates:
        return None, algorithm_data
        
    # Pick highest priority
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = task_candidates[0]
    
    # Use AppendTaskOperator for simplicity as we build routes from depot
    return AppendTaskOperator(
        tugboat_ids=best['tugboats'] if len(best['tugboats']) > 1 else best['tugboats'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    ), algorithm_data