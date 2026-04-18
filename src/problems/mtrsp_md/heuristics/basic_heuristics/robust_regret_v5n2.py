from src.problems.mtrsp_md.components import *
import math

def robust_regret_v5n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatiotemporal Regret Heuristic (RSRH).
    
    Fixes feasibility issues by implementing:
    1. Strict base capacity tracking.
    2. Accurate fuel look-ahead (including return-to-base).
    3. Precise time-window and planning horizon validation.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times
    
    EPS = 1e-6 # Small epsilon for numerical stability

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Current Tugboat States and Base Usage
    tug_states = []
    # base_id in problem is -1, -2... base_caps is 0-indexed.
    base_usage = {b_idx: 0 for b_idx in range(1, len(base_caps) + 1)}
    
    for k in range(num_tugboats):
        home_base_idx = abs(tug_bases[k])
        c_fuel, c_time, c_node = 0.0, 0.0, str(-home_base_idx)
        
        if routes[k]:
            base_usage[home_base_idx] += 1
            prev_node = str(-home_base_idx)
            for tid in routes[k]:
                # Travel to task
                key_travel = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(key_travel, 0.0)
                c_fuel += t_travel * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'base_idx': home_base_idx, 'hp': tug_hp[k], 'active': len(routes[k]) > 0
        })

    # 4. Evaluate Feasible Insertions for Tasks
    task_candidates = []
    
    # Prioritize tasks by urgency (latest start time)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:20]: # Sample for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            b_idx = tug['base_idx']
            
            # Constraint: Base Capacity (only for new departures)
            if not tug['active'] and base_usage[b_idx] >= base_caps[b_idx-1]:
                continue
            
            # Travel time to task
            key_to = f"{tug['node']}_{tid}"
            if key_to not in time_matrix: continue
            dist_to = time_matrix[key_to]
            
            arrival_time = tug['time'] + dist_to
            actual_start = max(arrival_time, task_tw_lower[t_idx])
            
            # Constraint: Time Window
            if actual_start > task_tw_upper[t_idx] + EPS: continue
            
            # Constraint: Planning Horizon (must return to base)
            key_return = f"{tid}_{num_tasks + b_idx}"
            if key_return not in time_matrix: continue
            dist_return = time_matrix[key_return]
            
            finish_time = actual_start + task_durations[t_idx]
            if finish_time + dist_return > horizon + EPS: continue
            
            # Constraint: Fuel Capacity (Total = current + travel_to + service + travel_back)
            f_to = dist_to * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_return = dist_return * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_to + f_service + f_return > tug_fuel_cap[k] + EPS:
                continue
                
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'start': actual_start, 
                'cost': f_to + f_service
            })
            
        if not feasible_tugs: continue
        
        # Greedy Coalition Building for Regret
        feasible_tugs.sort(key=lambda x: (x['start'], x['cost']))
        
        coalitions = []
        current_hp = 0.0
        selected_ids = []
        max_start = 0.0
        total_fuel_inc = 0.0
        
        for ft in feasible_tugs:
            selected_ids.append(ft['id'])
            current_hp += ft['hp']
            max_start = max(max_start, ft['start'])
            total_fuel_inc += ft['cost']
            
            if current_hp >= task_hp_req[t_idx] - EPS:
                if len(selected_ids) <= task_max_vessels[t_idx]:
                    coalitions.append({
                        'tugs': list(selected_ids), 
                        'start': max_start, 
                        'cost': total_fuel_inc
                    })
                if len(coalitions) >= 2: break # Only need top 2 for regret
        
        if coalitions:
            best = coalitions[0]
            # Calculate Regret
            regret = (coalitions[1]['cost'] - best['cost']) if len(coalitions) > 1 else 1000.0
            
            # Score: High regret, low start time (urgency), and high HP requirement tasks
            # Normalized values for robust balancing
            urgency_score = (horizon - task_tw_upper[t_idx]) / horizon
            hp_score = task_hp_req[t_idx] / max(task_hp_req) if any(task_hp_req) else 0
            
            score = (regret * 0.2) + (urgency_score * 50.0) + (hp_score * 10.0)
            
            task_candidates.append({
                'op': AppendTaskOperator(tugboat_ids=best['tugs'], task_id=tid, start_time=best['start']),
                'score': score
            })

    if not task_candidates:
        return None, {}

    # Select best candidate based on score
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}