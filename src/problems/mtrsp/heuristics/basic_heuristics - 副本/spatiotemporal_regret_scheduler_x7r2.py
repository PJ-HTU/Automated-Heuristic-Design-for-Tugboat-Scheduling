from src.problems.mtrsp.components import *
import math

def spatiotemporal_regret_scheduler_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Regret-based Scheduler.
    
    Strategy:
    1. Regret Analysis: Prioritize tasks where the difference between the best 
       and second-best assignment is largest.
    2. Spatio-Temporal Efficiency: Scores assignments based on travel distance 
       minimized and time window utilization.
    3. HP-Tightness: Prefers tugboat combinations that meet horsepower requirements 
       with minimum excess capacity to preserve large tugboats for heavy tasks.
    """
    
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Extract Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_left': problem_state['tugboat_fuel_capacity'][k] - fuel_used,
            'hp': problem_state['tugboat_horsepower'][k],
            'beta': problem_state['tugboat_beta'][k],
            'alpha': problem_state['tugboat_alpha'][k]
        })

    def evaluate_task_for_tug(tid, tug):
        """Calculates a score for a single tugboat assigned to a task."""
        t_idx = tid - 1
        tw_start = problem_state['task_time_window_lower'][t_idx]
        tw_end = problem_state['task_time_window_upper'][t_idx]
        duration = problem_state['task_service_time'][t_idx]
        
        # 1. Reachability
        move_key = f"{tug['loc']}_{tid}"
        if move_key not in time_matrix: return None
        
        arrival = tug['time'] + time_matrix[move_key]
        start_time = max(arrival, tw_start)
        end_time = start_time + duration
        
        # 2. Feasibility Checks
        if start_time > tw_end: return None
        
        return_key = f"{tid}_{num_tasks + 1}"
        return_time = time_matrix.get(return_key, 0.0)
        if end_time + return_time > planning_horizon: return None
        
        # Fuel Check
        travel_fuel = time_matrix[move_key] * tug['beta'] * tug['hp']
        service_fuel = duration * tug['alpha'] * tug['hp']
        return_fuel = return_time * tug['beta'] * tug['hp']
        if (travel_fuel + service_fuel + return_fuel) > tug['fuel_left']: return None
        
        # 3. Scoring (Lower is better)
        # Weight travel time and "waiting" time (slack)
        waiting_time = max(0, tw_start - arrival)
        efficiency_score = (time_matrix[move_key] * 1.5) + (waiting_time * 0.5)
        
        return {'tug_id': tug['id'], 'start_time': start_time, 'score': efficiency_score, 'hp': tug['hp']}

    task_candidates = []

    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = problem_state['task_min_horsepower'][t_idx]
        max_tugs = problem_state['task_max_tugs'][t_idx]
        
        # Find all feasible tugboats for this task
        feasible_tugs = []
        for tug in tug_states:
            eval_res = evaluate_task_for_tug(tid, tug)
            if eval_res:
                feasible_tugs.append(eval_res)
        
        if not feasible_tugs:
            continue
            
        # Grouping Logic: Best-Fit for Horsepower
        feasible_tugs.sort(key=lambda x: x['score'])
        
        # Try to find the best combination (Greedy approach for the set)
        selected_combo = []
        current_hp = 0
        max_start_time = 0
        total_score = 0
        
        # Build combo based on primary efficiency
        for ft in feasible_tugs:
            if len(selected_combo) >= max_tugs: break
            selected_combo.append(ft['tug_id'])
            current_hp += ft['hp']
            max_start_time = max(max_start_time, ft['start_time'])
            total_score += ft['score']
            if current_hp >= req_hp: break
            
        if current_hp < req_hp:
            continue
            
        # Calculate Regret: Difference to the "Second Best" tug for the first slot
        regret = 0
        if len(feasible_tugs) > 1:
            regret = feasible_tugs[1]['score'] - feasible_tugs[0]['score']
        
        # Penalty for wasting HP (preserve big tugs)
        hp_waste_penalty = (current_hp - req_hp) / req_hp * 10.0
        
        # Urgency: Time window closing
        urgency = 1.0 / (problem_state['task_time_window_upper'][t_idx] - max_start_time + 0.1)
        
        # Final Priority (Higher is better)
        priority = (regret * 2.0) + (urgency * 50.0) - (total_score * 1.0) - hp_waste_penalty
        
        task_candidates.append({
            'task_id': tid,
            'tug_ids': selected_combo,
            'start_time': max_start_time,
            'priority': priority
        })

    if not task_candidates:
        return None, algorithm_data

    # Sort by priority and pick the best
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = task_candidates[0]
    
    operator = AppendTaskOperator(
        tugboat_ids=best['tug_ids'] if len(best['tug_ids']) > 1 else best['tug_ids'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    )
    
    return operator, algorithm_data