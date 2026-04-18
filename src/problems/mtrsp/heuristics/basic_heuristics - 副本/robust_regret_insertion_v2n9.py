from src.problems.mtrsp.components import *
import math

def robust_regret_insertion_v2n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An improved regret-based insertion heuristic that uses normalized priority scores
    and a best-fit horsepower selection strategy to reduce performance variance.
    """
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Extract parameters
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
    
    # Instance stats for normalization
    avg_service = sum(task_service_time) / num_tasks if num_tasks > 0 else 1.0
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Pre-calculate current tugboat states
    tugboat_states = []
    for k in range(num_tugboats):
        # Use helper if available, otherwise manual calculation
        state = problem_state.get('get_tugboat_state', lambda x: None)(k)
        if state:
            curr_time = state['current_time']
            curr_loc = state['current_location']
        else:
            # Fallback manual calculation
            route = current_solution.routes[k]
            curr_time = 0.0
            curr_loc = 0
            if route:
                last_task = route[-1]
                curr_time = current_solution.task_start_times[last_task] + task_service_time[last_task-1]
                curr_loc = last_task
        
        fuel_used = problem_state.get('get_tugboat_fuel_used', lambda x: 0.0)(k)
        
        tugboat_states.append({
            'time': curr_time,
            'loc': curr_loc,
            'fuel': fuel_used
        })

    def get_feasible_combos(task_id):
        t_idx = task_id - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            # Travel from current location to task entrance
            travel_to = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            # Travel from task exit to depot (to ensure fuel feasibility for return)
            travel_back = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_service_time[t_idx]
            
            if start_time > task_tw_upper[t_idx] or end_time > planning_horizon:
                continue
                
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_to + travel_back)
            
            if state['fuel'] + service_fuel + transit_fuel > tugboat_fuel_cap[k]:
                continue
            
            options.append({
                'id': k,
                'start_time': start_time,
                'hp': tugboat_hp[k],
                'fuel_cost': service_fuel + transit_fuel,
                'efficiency': (service_fuel + transit_fuel) / tugboat_hp[k] if tugboat_hp[k] > 0 else 0
            })
            
        if not options:
            return []

        # Strategy: To reduce variance, we sort by start time and then efficiency
        # This prioritizes getting tasks done early to keep the schedule open
        options.sort(key=lambda x: (x['start_time'], x['efficiency']))
        
        combos = []
        # Try to build two distinct combos for regret calculation
        # Combo 1: Earliest possible start
        curr_hp = 0.0
        selected_ids = []
        max_s = 0.0
        total_c = 0.0
        
        # Best-fit HP strategy for the first combo
        sorted_for_fit = sorted(options, key=lambda x: x['hp'])
        
        for opt in options:
            if len(selected_ids) < max_tugs_allowed:
                selected_ids.append(opt['id'])
                curr_hp += opt['hp']
                max_s = max(max_s, opt['start_time'])
                total_c += opt['fuel_cost']
                if curr_hp >= min_hp_needed:
                    combos.append({'tugs': list(selected_ids), 'cost': total_c, 'start': max_s})
                    break
        
        # Combo 2: If we have enough options, try a different primary tug
        if len(options) > 1:
            # Skip the first tug used in combo 1 to see alternative cost
            alt_options = [o for o in options if o['id'] != (selected_ids[0] if selected_ids else -1)]
            curr_hp2, selected_ids2, max_s2, total_c2 = 0.0, [], 0.0, 0.0
            for opt in alt_options:
                if len(selected_ids2) < max_tugs_allowed:
                    selected_ids2.append(opt['id'])
                    curr_hp2 += opt['hp']
                    max_s2 = max(max_s2, opt['start_time'])
                    total_c2 += opt['fuel_cost']
                    if curr_hp2 >= min_hp_needed:
                        combos.append({'tugs': list(selected_ids2), 'cost': total_c2, 'start': max_s2})
                        break
        
        return combos

    scored_tasks = []
    for task_id in unassigned_tasks:
        combos = get_feasible_combos(task_id)
        if not combos:
            continue
            
        best = combos[0]
        t_idx = task_id - 1
        
        # Normalized Regret: Cost difference relative to task size
        if len(combos) > 1:
            regret = combos[1]['cost'] - best['cost']
        else:
            # High regret for tasks that are about to become unfeasible
            regret = problem_state['penalty_weight'] * 0.1 
            
        # Slack calculation
        slack = task_tw_upper[t_idx] - best['start']
        # Normalize slack by planning horizon to handle different time scales
        normalized_urgency = 1.0 / ((slack / planning_horizon) + 0.01)
        
        # Combined score with balanced weights
        # Regret handles fuel efficiency, Urgency handles time-window constraints
        priority_score = regret + (normalized_urgency * avg_service * 10.0)
        
        scored_tasks.append({
            'task_id': task_id,
            'priority': priority_score,
            'data': best
        })

    if not scored_tasks:
        return None, algorithm_data

    # Sort by priority descending
    scored_tasks.sort(key=lambda x: x['priority'], reverse=True)
    best_task = scored_tasks[0]
    
    target_tugs = best_task['data']['tugs']
    operator = AppendTaskOperator(
        tugboat_ids=target_tugs if len(target_tugs) > 1 else target_tugs[0],
        task_id=best_task['task_id'],
        start_time=best_task['data']['start']
    )

    return operator, algorithm_data