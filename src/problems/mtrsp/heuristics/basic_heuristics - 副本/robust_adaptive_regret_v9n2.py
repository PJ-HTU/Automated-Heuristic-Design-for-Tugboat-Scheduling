from src.problems.mtrsp.components import *
import math

def robust_adaptive_regret_v9n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved MTRSP heuristic focusing on stability via continuous adaptation and regret-based selection.
    
    Strategy:
    1. Continuous Weighting: Uses smooth transitions for priority weights based on completion rate.
    2. Resource Scarcity Index: Evaluates task urgency relative to global tugboat availability.
    3. Regret Logic: Identifies tasks that MUST be scheduled now because their alternatives are poor.
    4. Dynamic Fuel Buffering: Adjusts safety margins based on route progress.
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
    
    # Initialization
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # 1. Continuous Progress Metrics
    completion_rate = len(assigned_tasks) / num_tasks
    # Smooth weight transitions using linear interpolation
    fuel_w = 4.0 - (3.0 * completion_rate)
    risk_w = 1.0 + (4.0 * completion_rate)
    lookahead_w = 2.0
    
    # 2. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        # Using helper if available, else manual
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tugboat_fuel_cap[k] - fuel_used,
            'tasks_done': state['num_tasks_assigned']
        })

    # 3. Task Evaluation with Regret-like logic
    task_candidates = []
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        feasible_pools = []
        
        # Identify individual viable tugboats
        viable_tugs = []
        for k in range(num_tugboats):
            # Time check
            travel_key = f"{tug_states[k]['loc']}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            arrival = max(tug_states[k]['time'] + travel_time, task_tw_lower[t_idx])
            
            if arrival > task_tw_upper[t_idx] or arrival + task_service_time[t_idx] > planning_horizon:
                continue
                
            # Fuel check (with dynamic buffer: tighter at the end)
            fuel_buffer = 0.98 if completion_rate > 0.8 else 0.94
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            travel_fuel = tugboat_beta[k] * tugboat_hp[k] * travel_time
            return_fuel = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            if (service_fuel + travel_fuel + return_fuel) > tug_states[k]['fuel_rem'] * fuel_buffer:
                continue
                
            # Score this specific tugboat for this task
            efficiency = task_min_hp[t_idx] / tugboat_hp[k] if tugboat_hp[k] >= task_min_hp[t_idx] else 1.0
            tug_score = (efficiency * 20.0) + (1.0 / (travel_time + 0.5) * 10.0)
            viable_tugs.append({'id': k, 'arrival': arrival, 'score': tug_score, 'hp': tugboat_hp[k]})

        # Find best combination (Pool)
        if not viable_tugs:
            continue
            
        # Strategy: Try single tugboats first, then pairs
        best_pool = None
        second_best_score = -float('inf')
        
        # Single assignments
        singles = [t for t in viable_tugs if t['hp'] >= task_min_hp[t_idx]]
        singles.sort(key=lambda x: x['score'], reverse=True)
        
        # Multi assignments (simplified to top pairs to maintain speed/stability)
        pairs = []
        if task_max_tugs[t_idx] >= 2:
            viable_tugs.sort(key=lambda x: x['score'], reverse=True)
            for i in range(min(5, len(viable_tugs))):
                for j in range(i + 1, min(6, len(viable_tugs))):
                    t1, t2 = viable_tugs[i], viable_tugs[j]
                    if t1['hp'] + t2['hp'] >= task_min_hp[t_idx]:
                        max_arr = max(t1['arrival'], t2['arrival'])
                        if max_arr <= task_tw_upper[t_idx]:
                            pair_score = (t1['score'] + t2['score']) * 0.85 # Collaboration overhead
                            pairs.append({'ids': [t1['id'], t2['id']], 'arrival': max_arr, 'score': pair_score})
        
        all_options = []
        for s in singles: all_options.append({'ids': [s['id']], 'arrival': s['arrival'], 'score': s['score']})
        for p in pairs: all_options.append(p)
        all_options.sort(key=lambda x: x['score'], reverse=True)
        
        if not all_options:
            continue
            
        best_opt = all_options[0]
        regret = (best_opt['score'] - all_options[1]['score']) if len(all_options) > 1 else best_opt['score'] * 0.5
        
        # Task Priority Score
        tw_urgency = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 1.0)
        horizon_pressure = 1.0 / (task_tw_upper[t_idx] - min(t['arrival'] for t in viable_tugs) + 0.1)
        
        total_priority = (best_opt['score'] * fuel_w) + (regret * 2.0) + (tw_urgency * risk_w * 10) + (horizon_pressure * 5)
        
        task_candidates.append({
            'task_id': task_id,
            'tugboats': best_opt['ids'],
            'start_time': best_opt['arrival'],
            'priority': total_priority
        })

    if not task_candidates:
        return None, algorithm_data

    # Select best task
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    selected = task_candidates[0]
    
    # Create Operator
    t_ids = selected['tugboats']
    # Check if we can append (standard for greedy construction)
    can_append = True
    for k in t_ids:
        if current_solution.routes[k]:
            last_task = current_solution.routes[k][-1]
            finish_time = current_solution.task_start_times[last_task] + task_service_time[last_task-1]
            if selected['start_time'] < finish_time:
                can_append = False
                break
    
    if can_append:
        op = AppendTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=selected['task_id'],
            start_time=selected['start_time']
        )
    else:
        # Fallback to insertion at the end (safe consistent behavior)
        pos = [len(current_solution.routes[k]) for k in t_ids]
        op = InsertTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=selected['task_id'],
            positions=pos if len(pos) > 1 else pos[0],
            start_time=selected['start_time']
        )
        
    return op, algorithm_data