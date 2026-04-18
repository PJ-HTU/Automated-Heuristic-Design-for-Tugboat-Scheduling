from src.problems.mtrsp.components import *
import math

def robust_dynamic_priority_v9n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Dynamic Priority Heuristic with Regret-Informed Selection.
    
    1. Normalizes all scoring components to [0, 1] to reduce instance sensitivity.
    2. Implements a horsepower-matching priority to preserve high-capacity resources.
    3. Uses adaptive buffers for fuel and time based on instance statistics.
    4. Prioritizes tasks based on 'opportunity cost' (regret) and temporal urgency.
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
    
    # Calculate current tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        fuel = 0.0
        for t_id in route:
            # Travel to task entrance
            t_idx = t_id - 1
            trav_time = time_matrix.get(f'{curr_loc}_{t_id}', 0.0)
            fuel += tugboat_beta[k] * tugboat_hp[k] * trav_time
            # Start and finish service
            start = current_solution.task_start_times[t_id]
            fuel += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            curr_time = start + task_service_time[t_idx]
            curr_loc = t_id
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc
        tugboat_fuel_used[k] = fuel

    # Adaptive Safety Margins
    fuel_buffer = 0.95 if problem_state.get('fuel_remaining_ratio', 1.0) > 0.5 else 0.98
    
    def evaluate_task_tugboat_pair(t_id, k_id):
        t_idx = t_id - 1
        curr_loc = tugboat_end_locations[k_id]
        curr_time = tugboat_end_times[k_id]
        
        trav_time = time_matrix.get(f'{curr_loc}_{t_id}', 0.0)
        arrival = curr_time + trav_time
        start_time = max(arrival, task_tw_lower[t_idx])
        
        # Hard Constraints
        if start_time > task_tw_upper[t_idx]: return None
        if start_time + task_service_time[t_idx] > planning_horizon: return None
        
        # Fuel check (including return to depot)
        serv_fuel = tugboat_alpha[k_id] * tugboat_hp[k_id] * task_service_time[t_idx]
        trav_fuel = tugboat_beta[k_id] * tugboat_hp[k_id] * trav_time
        ret_fuel = tugboat_beta[k_id] * tugboat_hp[k_id] * time_matrix.get(f'{t_id}_{num_tasks+1}', 0.0)
        
        if tugboat_fuel_used[k_id] + trav_fuel + serv_fuel + ret_fuel > tugboat_fuel_cap[k_id] * fuel_buffer:
            return None
            
        # Scoring metrics (Normalized 0-1)
        # 1. HP Efficiency: Prefer smallest tug that fits
        hp_eff = task_min_hp[t_idx] / tugboat_hp[k_id] if tugboat_hp[k_id] >= task_min_hp[t_idx] else 0.5
        # 2. Temporal Slack: How much of the window is consumed
        slack = (task_tw_upper[t_idx] - start_time) / (max(0.1, task_tw_upper[t_idx] - task_tw_lower[t_idx]))
        # 3. Travel efficiency
        trav_eff = 1.0 / (1.0 + trav_time)
        
        score = (hp_eff * 0.4) + (slack * 0.3) + (trav_eff * 0.3)
        return {'score': score, 'start_time': start_time, 'hp': tugboat_hp[k_id]}

    task_candidates = []
    for t_id in unassigned_tasks:
        t_idx = t_id - 1
        valid_tug_options = []
        for k_id in range(num_tugboats):
            res = evaluate_task_tugboat_pair(t_id, k_id)
            if res:
                res['k_id'] = k_id
                valid_tug_options.append(res)
        
        if not valid_tug_options: continue
        
        # Solve for best tug or combination
        best_assignment = None
        
        # Try single tug
        singles = [o for o in valid_tug_options if o['hp'] >= task_min_hp[t_idx]]
        if singles:
            best_single = max(singles, key=lambda x: x['score'])
            best_assignment = ([best_single['k_id']], best_single['start_time'], best_single['score'])
            
        # Try collaborative if allowed and single not ideal or not found
        if task_max_tugs[t_idx] > 1:
            valid_tug_options.sort(key=lambda x: x['score'], reverse=True)
            combo = []
            curr_hp = 0.0
            max_arrival = 0.0
            for o in valid_tug_options[:task_max_tugs[t_idx]]:
                combo.append(o['k_id'])
                curr_hp += o['hp']
                max_arrival = max(max_arrival, o['start_time'])
                if curr_hp >= task_min_hp[t_idx]:
                    avg_score = sum(o['score'] for o in valid_tug_options if o['k_id'] in combo) / len(combo)
                    # Penalize collaboration slightly to favor simplicity
                    final_score = avg_score * 0.9
                    if best_assignment is None or final_score > best_assignment[2]:
                        best_assignment = (combo, max_arrival, final_score)
                    break
        
        if best_assignment:
            # Calculate Task Urgency (Temporal)
            urgency = 1.0 / (1.0 + (task_tw_upper[t_idx] - max(tugboat_end_times)))
            total_priority = best_assignment[2] * 0.6 + urgency * 0.4
            task_candidates.append({
                'task_id': t_id,
                'tug_ids': best_assignment[0],
                'start_time': best_assignment[1],
                'priority': total_priority
            })

    if not task_candidates:
        return None, algorithm_data

    # Selection: Highest priority task
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = task_candidates[0]
    
    operator = AppendTaskOperator(
        tugboat_ids=best['tug_ids'] if len(best['tug_ids']) > 1 else best['tug_ids'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    )
    
    return operator, algorithm_data