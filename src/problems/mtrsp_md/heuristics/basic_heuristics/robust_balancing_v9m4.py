from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_balancing_v9m4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Balancing Heuristic (RBH) - Version v9m4
    
    Refines selection logic to reduce performance variance by:
    1. Adaptive Weighting: Adjusts urgency vs cost based on Time Window Tightness.
    2. Opportunity Cost: Penalizes using high-HP tugs for low-HP tasks.
    3. Temporal Slack: Prioritizes tasks with the least remaining flexibility.
    4. Enhanced Return Logic: Considers both fuel and time impact of returning home.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    # Extract instance statistics for adaptive behavior
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted_tasks:
        return None, {}

    # 3. Calculate Tugboat States
    tug_states = []
    base_counts = {i: 0 for i in range(len(base_cap))}
    
    avg_tug_hp = sum(tug_hp) / num_tugboats if num_tugboats > 0 else 1.0
    
    for k in range(num_tugboats):
        b_id = tug_base_map[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_counts[b_idx] += 1
            prev = str(b_id)
            for t_id in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{t_id}", 0.0) * tug_beta[k] * tug_hp[k]
                c_fuel += task_durations[t_id-1] * tug_alpha[k] * tug_hp[k]
                c_time = task_start_times[t_id] + task_durations[t_id-1]
                prev = str(t_id)
            c_node = prev
            
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel_used': c_fuel,
            'rem_fuel': tug_fuel_cap[k] - c_fuel, 'b_id': b_id, 'b_idx': b_idx,
            'hp': tug_hp[k], 'is_at_base': not routes[k]
        })

    # 4. Scoring Logic
    # Adjust weights based on instance characteristics
    # If windows are tight, urgency weight increases. If resources are tight, cost weight increases.
    w_urgency = 6.0 if tw_tightness < 0.3 else 4.0
    w_cost = 2.0 if resource_slack < 1.2 else 1.0
    
    best_op = None
    best_global_score = -float('inf')
    
    # Sort tasks by deadline and slack
    uncompleted_tasks.sort(key=lambda t: (task_tw_upper[t-1], task_tw_upper[t-1] - task_tw_lower[t-1]))
    
    # Adaptive search window
    search_pool = uncompleted_tasks[:25] 
    
    for t_id in search_pool:
        t_idx = t_id - 1
        req_hp = task_hp_req[t_idx]
        m_tugs = task_max_tugs[t_idx]
        
        # Find feasible tugboats for this task
        feasible_k = []
        for tug in tug_states:
            k = tug['k']
            if tug['is_at_base'] and base_counts[tug['b_idx']] >= base_cap[tug['b_idx']]:
                continue
            
            tk = f"{tug['node']}_{t_id}"
            if tk not in time_matrix: continue
            
            arr = tug['time'] + time_matrix[tk]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            # Check return
            dest = num_tasks + abs(tug['b_id'])
            rk = f"{t_id}_{dest}"
            if rk not in time_matrix: continue
            ret_t = time_matrix[rk]
            
            if start + task_durations[t_idx] + ret_t > planning_horizon: continue
            
            f_task = (time_matrix[tk] * tug_beta[k] + task_durations[t_idx] * tug_alpha[k]) * tug['hp']
            f_ret = ret_t * tug_beta[k] * tug['hp']
            
            if f_task + f_ret > tug['rem_fuel']: continue
            
            # Opportunity cost: penalize using massive tugs for tiny tasks
            hp_waste = max(0, tug['hp'] - req_hp) / avg_tug_hp
            
            feasible_k.append({
                'k': k, 'hp': tug['hp'], 'arr': arr, 'cost': f_task, 
                'ret_cost': f_ret, 'waste': hp_waste
            })
            
        if not feasible_k: continue
        
        # Sort candidates by combined efficiency
        feasible_k.sort(key=lambda x: x['cost'] + 0.5 * x['ret_cost'] + 10.0 * x['waste'])
        
        # Coalition building (Heuristic search)
        best_coalition = None
        min_coalition_cost = float('inf')
        
        # Consider subsets of top candidates
        candidates = feasible_k[:min(len(feasible_k), 10)]
        for r in range(1, min(len(candidates), m_tugs) + 1):
            for combo in combinations(candidates, r):
                if sum(c['hp'] for c in combo) < req_hp: continue
                
                c_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if c_start > task_tw_upper[t_idx]: continue
                
                c_cost = sum(c['cost'] for c in combo)
                if c_cost < min_coalition_cost:
                    min_coalition_cost = c_cost
                    best_coalition = {'tugs': [c['k'] for c in combo], 'start': c_start}
        
        if best_coalition:
            # Urgency: 1.0 is most urgent (deadline now), 0.0 is least
            urgency = (planning_horizon - task_tw_upper[t_idx]) / planning_horizon
            # Temporal Slack: 1.0 is no slack
            slack_ratio = 1.0 - ((task_tw_upper[t_idx] - best_coalition['start']) / planning_horizon)
            
            # Normalized Cost
            norm_cost = min_coalition_cost / (avg_tug_hp * 100.0) # Scaling factor
            
            score = (w_urgency * urgency) + (1.5 * slack_ratio) - (w_cost * norm_cost)
            
            if score > best_global_score:
                best_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=t_id,
                    start_time=best_coalition['start']
                )

    return best_op, {}