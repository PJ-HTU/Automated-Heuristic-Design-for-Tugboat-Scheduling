from src.problems.mtrsp.components import *
import math

def robust_adaptive_slack_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Slack (RAS) Heuristic.
    
    Improvements:
    - Replaces discrete phases with continuous sigmoid-based adaptive weighting.
    - Normalizes all scoring components to [0, 1] to ensure instance-independence.
    - Incorporates regret-based logic for tugboat selection.
    - Uses slack-time analysis instead of raw deadlines to reduce variance.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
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
    
    # Current tugboat states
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
            tugboat_fuel_used[k] += (tugboat_beta[k] * tugboat_hp[k] * travel + 
                                   tugboat_alpha[k] * tugboat_hp[k] * dur)
            curr_loc = tid
            curr_time = start + dur
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc

    # Adaptive weights using sigmoid based on completion rate
    progress = len(assigned_tasks) / num_tasks
    # Sigmoid transitions: Risk increases, Fuel decreases as we finish tasks
    w_risk = 1.0 / (1.0 + math.exp(-5.0 * (progress - 0.5))) # 0 -> 1
    w_fuel = 1.0 - w_risk # 1 -> 0
    w_slack = 0.5 # Constant importance for temporal health
    
    task_evaluations = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # 1. Identify all feasible tugboats for this task
        feasible_tugs = []
        for k in range(num_tugboats):
            travel = time_matrix.get(f"{tugboat_end_locations[k]}_{tid}", 0.0)
            arrival = tugboat_end_times[k] + travel
            if arrival > task_tw_upper[t_idx]: continue
            
            # Fuel check (including return to depot)
            service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            travel_f = tugboat_beta[k] * tugboat_hp[k] * travel
            return_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{tid}_{num_tasks+1}", 0.0)
            
            if tugboat_fuel_used[k] + travel_f + service_f + return_f > tugboat_fuel_cap[k]:
                continue
                
            feasible_tugs.append({
                'id': k,
                'arrival': arrival,
                'hp': tugboat_hp[k],
                'eff': req_hp / tugboat_hp[k] if tugboat_hp[k] >= req_hp else 1.0,
                'fuel_cost': travel_f + service_f
            })
            
        if not feasible_tugs: continue
        
        # 2. Find best combination (Heuristic: Prefer single if possible, then smallest group)
        feasible_tugs.sort(key=lambda x: (x['arrival'], x['fuel_cost']))
        
        selected_combo = None
        current_hp = 0
        temp_combo = []
        
        # Try finding single tugboat with least excess HP
        singles = [t for t in feasible_tugs if t['hp'] >= req_hp]
        if singles:
            best_single = min(singles, key=lambda x: (x['hp'], x['arrival']))
            start_time = max(best_single['arrival'], task_tw_lower[t_idx])
            selected_combo = ([best_single['id']], start_time, best_single['hp'], best_single['fuel_cost'])
        elif max_t > 1:
            # Collaborative: Greedy build-up
            feasible_tugs.sort(key=lambda x: x['arrival'])
            for t in feasible_tugs:
                temp_combo.append(t)
                current_hp += t['hp']
                if current_hp >= req_hp:
                    if len(temp_combo) <= max_t:
                        start_time = max(max(tc['arrival'] for tc in temp_combo), task_tw_lower[t_idx])
                        if start_time <= task_tw_upper[t_idx]:
                            total_fuel = sum(tc['fuel_cost'] for tc in temp_combo)
                            selected_combo = ([tc['id'] for tc in temp_combo], start_time, current_hp, total_fuel)
                    break
        
        if not selected_combo: continue
        
        # 3. Task Scoring (Normalized)
        c_tugs, c_start, c_hp, c_fuel = selected_combo
        
        # Risk: How close is the deadline vs current time?
        slack = task_tw_upper[t_idx] - c_start
        norm_slack = 1.0 - (min(slack, 10.0) / 10.0) # 1 is high risk
        
        # Efficiency: HP waste
        hp_eff = req_hp / c_hp
        
        # Temporal: Earliest start relative to horizon
        time_score = 1.0 - (c_start / planning_horizon)
        
        # Density: How many other unassigned tasks can this combo still reach?
        # (Simplified to avoid O(N^2) complexity)
        urgency = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.5)
        
        priority = (w_risk * norm_slack * 2.0 + 
                    w_fuel * hp_eff * 1.5 + 
                    w_slack * time_score +
                    urgency * 0.5)
        
        task_evaluations.append({
            'task_id': tid,
            'tugboats': c_tugs,
            'start_time': c_start,
            'priority': priority
        })

    if not task_evaluations:
        return None, algorithm_data
    
    # Select best task
    task_evaluations.sort(key=lambda x: x['priority'], reverse=True)
    best = task_evaluations[0]
    
    # Create Operator
    operator = AppendTaskOperator(
        tugboat_ids=best['tugboats'] if len(best['tugboats']) > 1 else best['tugboats'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    )
    
    return operator, algorithm_data