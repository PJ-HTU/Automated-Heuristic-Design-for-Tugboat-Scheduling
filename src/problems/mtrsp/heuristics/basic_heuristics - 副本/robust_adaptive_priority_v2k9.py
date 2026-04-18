from src.problems.mtrsp.components import *
import math

def robust_adaptive_priority_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Priority Heuristic with Regret-based Selection.
    
    Improvements:
    1. Continuous weight scaling to prevent abrupt strategy shifts.
    2. Regret-based tugboat assignment to minimize resource waste.
    3. Global statistic normalization (using max_travel_time and planning_horizon).
    4. Dynamic fuel safety buffers based on current utilization.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    unassigned_tasks = problem_state.get('unassigned_tasks', [])
    if not unassigned_tasks:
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
    max_travel = problem_state.get('max_travel_time', 1.0)
    
    # State tracking
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Calculate continuous weights based on completion rate
    progress = len(current_solution.task_tugboats) / num_tasks
    # Smooth transitions using linear interpolation
    fuel_w = 3.5 - (2.5 * progress)
    risk_w = 1.5 + (3.0 * progress)
    lookahead_w = 2.0 + (1.0 * progress)
    
    # Pre-calculate tugboat states
    tug_end_times = [0.0] * num_tugboats
    tug_end_locs = [0] * num_tugboats
    tug_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        state = problem_state.get('get_tugboat_state', lambda x: {})(k)
        if state:
            tug_end_times[k] = state.get('current_time', 0.0)
            tug_end_locs[k] = state.get('current_location', 0)
            tug_fuel_used[k] = problem_state.get('get_tugboat_fuel_used', lambda x: 0.0)(k)

    def evaluate_task_tugboat_pair(t_id, k_id):
        t_idx = t_id - 1
        travel_key = f"{tug_end_locs[k_id]}_{t_id}"
        travel_time = time_matrix.get(travel_key, 0.0)
        arrival = tug_end_times[k_id] + travel_time
        
        if arrival > task_tw_upper[t_idx]:
            return None
            
        start_time = max(arrival, task_tw_lower[t_idx])
        if start_time + task_service_time[t_idx] > planning_horizon:
            return None
            
        # Fuel check with dynamic safety margin (tighter as we progress)
        safety_margin = 0.98 - (0.05 * progress)
        service_fuel = tugboat_alpha[k_id] * tugboat_hp[k_id] * task_service_time[t_idx]
        travel_fuel = tugboat_beta[k_id] * tugboat_hp[k_id] * travel_time
        return_fuel = tugboat_beta[k_id] * tugboat_hp[k_id] * time_matrix.get(f"{t_id}_{num_tasks+1}", 0.0)
        
        total_needed = tug_fuel_used[k_id] + service_fuel + travel_fuel + return_fuel
        if total_needed > tugboat_fuel_cap[k_id] * safety_margin:
            return None
            
        # Score components
        efficiency = tugboat_hp[k_id] / (service_fuel + travel_fuel + 0.1)
        proximity = 1.0 - (travel_time / (max_travel + 0.1))
        
        return {
            'start_time': start_time,
            'score': (efficiency * 0.4 + proximity * 0.6),
            'hp': tugboat_hp[k_id]
        }

    task_options = []
    for t_id in unassigned_tasks:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        
        # Find all feasible tugboats
        feasible_tugs = []
        for k_id in range(num_tugboats):
            res = evaluate_task_tugboat_pair(t_id, k_id)
            if res:
                res['id'] = k_id
                feasible_tugs.append(res)
        
        if not feasible_tugs:
            continue
            
        # Sort by individual score
        feasible_tugs.sort(key=lambda x: x['score'], reverse=True)
        
        # Strategy: Find minimal set that satisfies HP
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        # Greedy selection of tugs for this specific task
        for tug in feasible_tugs:
            if current_hp < req_hp and len(selected_tugs) < task_max_tugs[t_idx]:
                selected_tugs.append(tug['id'])
                current_hp += tug['hp']
                latest_arrival = max(latest_arrival, tug['start_time'])
        
        if current_hp >= req_hp:
            # Task Urgency Score
            tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
            urgency = 1.0 / (tw_width / planning_horizon + 0.05)
            
            # Opportunity Cost (Regret): Score diff between best and average feasible tugs
            avg_score = sum(t['score'] for t in feasible_tugs) / len(feasible_tugs)
            regret = feasible_tugs[0]['score'] - avg_score
            
            # Final priority
            priority = (urgency * risk_w) + (regret * lookahead_w) + (current_hp/req_hp * -fuel_w)
            
            task_options.append({
                'task_id': t_id,
                'tugboats': selected_tugs,
                'start_time': latest_arrival,
                'priority': priority
            })

    if not task_options:
        return None, algorithm_data

    # Robust selection: Sort by priority
    task_options.sort(key=lambda x: x['priority'], reverse=True)
    best = task_options[0]
    
    # Decide Operator
    is_append = True
    for k in best['tugboats']:
        if tug_end_times[k] > best['start_time'] + 0.001:
            is_append = False
            break
            
    if is_append:
        op = AppendTaskOperator(
            tugboat_ids=best['tugboats'] if len(best['tugboats']) > 1 else best['tugboats'][0],
            task_id=best['task_id'],
            start_time=best['start_time']
        )
    else:
        # Fallback to insertion at end if time propagation allows
        positions = [len(current_solution.routes[k]) for k in best['tugboats']]
        op = InsertTaskOperator(
            tugboat_ids=best['tugboats'] if len(best['tugboats']) > 1 else best['tugboats'][0],
            task_id=best['task_id'],
            positions=positions if len(best['tugboats']) > 1 else positions[0],
            start_time=best['start_time']
        )
        
    return op, algorithm_data