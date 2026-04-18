from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def balanced_adaptive_v6r9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Adaptive Heuristic (BAH) - Version v6r9
    
    Improvements:
    1. Dynamic Scopes: Search scope adapts to problem size and completion rate.
    2. Resource Stewardship: Penalizes HP-over-assignment when resource slack is low.
    3. Temporal Slack Awareness: Prioritizes assignments that leave more 'future time' for tugs.
    4. Adaptive Weighting: Uses instance statistics (Time Window Tightness) to balance urgency and cost.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    # Instance Statistics for adaptation
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    res_slack = problem_state.get('Resource Slack Index', 1.0)
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Tugboat States & System Stats
    tug_states = []
    base_usage = {i: 0 for i in range(len(base_capacity))}
    
    avg_tug_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1.0
    
    # Reference fuel for normalization
    avg_fuel_rate_service = (sum(tugboat_alpha) / num_tugboats) * avg_tug_hp if num_tugboats > 0 else 1.0
    avg_fuel_rate_travel = (sum(tugboat_beta) / num_tugboats) * avg_tug_hp if num_tugboats > 0 else 1.0
    ref_fuel = (1.5 * avg_fuel_rate_travel) + (2.0 * avg_fuel_rate_service)
    ref_fuel = max(ref_fuel, 1.0)
    
    for k in range(num_tugboats):
        b_id = tugboat_base_assignment[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time = 0.0, 0.0
        if not routes[k]:
            c_node = str(b_id)
        else:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for t_id in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{t_id}", 0.0) * tugboat_beta[k] * tugboat_horsepower[k]
                s_start = task_start_times[t_id]
                dur = task_service_time[t_id - 1]
                c_fuel += dur * tugboat_alpha[k] * tugboat_horsepower[k]
                c_time = s_start + dur
                prev = str(t_id)
            c_node = prev
            
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel_rem': tugboat_fuel_capacity[k] - c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tugboat_horsepower[k], 
            'is_idle': (len(routes[k]) == 0)
        })

    # 4. Adaptive Urgency Sorting
    uncompleted_tasks_ids.sort(key=lambda t: (task_time_window_upper[t-1], task_time_window_lower[t-1]))
    
    # Adaptive Search Logic
    best_op = None
    best_score = -float('inf')
    
    # Dynamic scope: search more tasks if we have many uncompleted
    scope = max(15, int(len(uncompleted_tasks_ids) * 0.3))
    candidate_pools = [uncompleted_tasks_ids[:scope], uncompleted_tasks_ids[scope:]]
    
    # Dynamic weighting based on instance tightness
    # Tight instances -> priority on urgency. Loose instances -> priority on fuel.
    w_urgency = 4.0 + (3.0 * tw_tightness)
    w_cost = 2.0 - tw_tightness
    
    for pool in candidate_pools:
        if best_op: break
        
        for t_id in pool:
            t_idx = t_id - 1
            req_hp = task_min_horsepower[t_idx]
            max_tugs = task_max_tugs[t_idx]
            
            feasible_tugs = []
            for tug in tug_states:
                if tug['is_idle'] and base_usage[tug['b_idx']] >= base_capacity[tug['b_idx']]:
                    continue
                
                tk = f"{tug['node']}_{t_id}"
                if tk not in time_matrix: continue
                
                arr = tug['time'] + time_matrix[tk]
                start = max(arr, task_time_window_lower[t_idx])
                if start > task_time_window_upper[t_idx]: continue
                
                dur = task_service_time[t_idx]
                dest_node = num_tasks + abs(tug['b_id'])
                rk = f"{t_id}_{dest_node}"
                if rk not in time_matrix: continue
                ret_t = time_matrix[rk]
                
                if start + dur + ret_t > planning_horizon: continue
                
                f_trip = (time_matrix[tk] * tugboat_beta[tug['k']] * tug['hp']) + \
                         (dur * tugboat_alpha[tug['k']] * tug['hp']) + \
                         (ret_t * tugboat_beta[tug['k']] * tug['hp'])
                
                if f_trip > tug['fuel_rem']: continue
                
                # Metric: Cost + Return Slack (higher slack is better)
                ret_slack = planning_horizon - (start + dur + ret_t)
                feasible_tugs.append({
                    'k': tug['k'], 'hp': tug['hp'], 'arrival': arr, 
                    'm_cost': (f_trip - (ret_t * tugboat_beta[tug['k']] * tug['hp'])),
                    'slack': ret_slack, 'b_idx': tug['b_idx']
                })
            
            if not feasible_tugs: continue
            
            # Sort tugs by marginal cost and base balance
            feasible_tugs.sort(key=lambda x: (x['m_cost'] / ref_fuel) - 0.1 * (x['slack'] / planning_horizon))
            
            # Coalition search
            subset = feasible_tugs[:min(len(feasible_tugs), 12)]
            best_coalition = None
            min_coalition_cost = float('inf')
            
            for r in range(1, min(len(subset), max_tugs) + 1):
                for combo in combinations(subset, r):
                    if sum(c['hp'] for c in combo) < req_hp: continue
                    
                    c_start = max(max(c['arrival'] for c in combo), task_time_window_lower[t_idx])
                    if c_start > task_time_window_upper[t_idx]: continue
                    
                    c_cost = sum(c['m_cost'] for c in combo)
                    
                    # HP Efficiency: avoid using massive tugs for tiny tasks if resources are tight
                    hp_waste = (sum(c['hp'] for c in combo) - req_hp) / avg_tug_hp
                    efficiency_penalty = hp_waste * (1.0 / (res_slack + 0.1))
                    
                    effective_cost = c_cost + (efficiency_penalty * ref_fuel * 0.1)
                    
                    if effective_cost < min_coalition_cost:
                        min_coalition_cost = effective_cost
                        best_coalition = {'tugs': [c['k'] for c in combo], 'start': c_start, 'cost': c_cost}
            
            if best_coalition:
                urgency = (planning_horizon - task_time_window_upper[t_idx]) / planning_horizon
                norm_cost = best_coalition['cost'] / ref_fuel
                
                # Final Score
                score = (w_urgency * urgency) - (w_cost * norm_cost)
                
                # Small bonus for tasks requiring many tugs (harder to schedule later)
                if req_hp > avg_tug_hp: score += 0.15
                
                if score > best_score:
                    best_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=best_coalition['tugs'],
                        task_id=t_id,
                        start_time=best_coalition['start']
                    )
                    
    return best_op, {}