from src.problems.mtrsp.components import *
import math

def robust_regret_insertion_v9m4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An improved regret-based insertion heuristic that enhances stability by 
    normalizing regret scores and balancing fuel efficiency with temporal urgency.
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
    penalty_weight = problem_state.get('penalty_weight', 10000.0)
    
    # Identified unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Pre-calculate current tugboat states
    tugboat_states = []
    for k in range(num_tugboats):
        # We use the helper if available, otherwise manual calculation for robustness
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        
        if route:
            last_task = route[-1]
            curr_loc = last_task
            curr_time = current_solution.task_start_times[last_task] + task_service_time[last_task-1]
        
        # Calculate fuel used via helper to ensure accuracy with model
        fuel_used = 0.0
        if 'get_tugboat_fuel_used' in problem_state:
            fuel_used = problem_state['get_tugboat_fuel_used'](k, current_solution)
        else:
            # Fallback manual calculation
            temp_loc = 0
            for t_id in route:
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{temp_loc}_{t_id}", 0.0)
                fuel_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_id-1]
                temp_loc = t_id
            if route:
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{temp_loc}_{num_tasks+1}", 0.0)

        tugboat_states.append({'time': curr_time, 'loc': curr_loc, 'fuel': fuel_used})

    def get_best_tugboat_combos(task_id):
        t_idx = task_id - 1
        options = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            travel_to = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            travel_back = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            # If the tugboat is already at the task exit (from a previous task), 
            # travel_to might be exit_i to start_task.
            
            arr_time = state['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx] or (start_time + task_service_time[t_idx]) > planning_horizon:
                continue
            
            service_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            transit_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_to + travel_back)
            
            # Check fuel capacity
            if state['fuel'] + service_fuel + transit_fuel > tugboat_fuel_cap[k]:
                continue
                
            options.append({
                'id': k,
                'cost': service_fuel + transit_fuel,
                'start': start_time,
                'hp': tugboat_hp[k]
            })
        
        if not options: return []

        # Sort by cost primarily, then start time
        options.sort(key=lambda x: (x['cost'], x['start']))
        
        results = []
        # Find multiple combinations to calculate regret
        # We use a window-based approach to find different valid sets of tugboats
        for start_idx in range(min(len(options), 3)):
            selected = []
            c_hp = 0.0
            c_cost = 0.0
            c_start = 0.0
            for i in range(start_idx, len(options)):
                opt = options[i]
                selected.append(opt['id'])
                c_hp += opt['hp']
                c_cost += opt['cost']
                c_start = max(c_start, opt['start'])
                
                if len(selected) <= task_max_tugs[t_idx] and c_hp >= task_min_hp[t_idx]:
                    if c_start <= task_tw_upper[t_idx]:
                        results.append({'tugs': list(selected), 'cost': c_cost, 'start': c_start})
                        break
            if len(results) >= 2: break
        return results

    task_candidates = []
    for task_id in unassigned_tasks:
        combos = get_best_tugboat_combos(task_id)
        if not combos: continue
        
        best = combos[0]
        # Robust Regret: use penalty weight if no second option, but scaled by task size
        if len(combos) > 1:
            regret = combos[1]['cost'] - best['cost']
        else:
            # Scale "missing option" penalty by horsepower requirement to stay instance-agnostic
            regret = penalty_weight * (task_min_hp[task_id-1] / sum(tugboat_hp))

        # Slack and Timing Urgency
        slack = task_tw_upper[task_id-1] - best['start']
        # Use a more stable urgency metric: ratio of remaining window
        window_width = (task_tw_upper[task_id-1] - task_tw_lower[task_id-1]) + 0.1
        urgency = 1.0 - (slack / window_width)
        
        # Priority Score: Regret + Urgency component
        # Normalized by fuel consumption scale
        priority = regret + (urgency * 500.0)
        
        task_candidates.append({
            'task_id': task_id,
            'priority': priority,
            'best_op': best
        })

    if not task_candidates:
        return None, algorithm_data

    # Sort by priority (desc) and tie-break with earliest start time
    task_candidates.sort(key=lambda x: (-x['priority'], x['best_op']['start']))
    
    winner = task_candidates[0]
    op_info = winner['best_op']
    
    operator = AppendTaskOperator(
        tugboat_ids=op_info['tugs'],
        task_id=winner['task_id'],
        start_time=op_info['start']
    )

    return operator, algorithm_data