from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_coalition_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Coalition (RBC) Heuristic.
    
    This heuristic improves stability by using adaptive search windows and 
    dual-strategy coalition building (Efficiency vs. Power).
    """
    
    # 1. Extract Data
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

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Tugboat Status and Base Usage
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-num_bases, 0)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                t_idx = tid - 1
                travel_key = f"{prev}_{tid}"
                c_fuel += time_matrix.get(travel_key, 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort tasks by a mix of urgency and horsepower demand
    # This prevents the "scope" from ignoring hard-to-satisfy tasks
    def task_criticality(tid):
        t_idx = tid - 1
        window_width = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.1
        return (task_hp_req[t_idx] / sum(tug_hp)) * 5.0 - (task_tw_upper[t_idx] / horizon) * 2.0 - (window_width / horizon)

    uncompleted.sort(key=task_criticality, reverse=True)
    search_limit = min(len(uncompleted), 25) # Wider search for stability
    
    for tid in uncompleted[:search_limit]:
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'ret_cost': f_return,
                'slack': horizon - (start_time + task_durations[t_idx] + ret_time)
            })

        if not feasible_pool: continue

        # 5. Dual-Strategy Coalition Building
        best_task_coalition = None
        min_task_cost = float('inf')
        
        strategies = [
            sorted(feasible_pool, key=lambda x: x['cost'] / (x['hp'] + 0.1)), # Efficiency
            sorted(feasible_pool, key=lambda x: x['hp'], reverse=True)       # Power
        ]
        
        for pool in strategies:
            selected = []
            current_hp = 0.0
            pool_subset = pool[:12] # Slightly larger subset for combination checks
            
            for r in range(1, min(len(pool_subset), task_max_vessels[t_idx]) + 1):
                for combo in combinations(pool_subset, r):
                    if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                    
                    sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                    if sync_start > task_tw_upper[t_idx]: continue
                    
                    # Horizon check for all
                    valid_horizon = True
                    for c in combo:
                        ret_key = f"{tid}_{num_tasks + abs(tug_states[c['id']]['b_id'])}"
                        if sync_start + task_durations[t_idx] + time_matrix[ret_key] > horizon:
                            valid_horizon = False
                            break
                    if not valid_horizon: continue
                    
                    total_c = sum(c['cost'] for c in combo)
                    if total_c < min_task_cost:
                        min_task_cost = total_c
                        best_task_coalition = {
                            'tugs': [c['id'] for c in combo],
                            'start': sync_start,
                            'avg_slack': sum(c['slack'] for c in combo) / r
                        }
        
        if best_task_coalition:
            # 6. Normalized Scoring
            # Bottleneck: How many tugboats could have done this?
            rsi = len(feasible_pool) / num_tugboats
            # Urgency: How close to the deadline?
            urgency = (task_tw_upper[t_idx] - best_task_coalition['start']) / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
            # Slack: Remaining time for the tugboats
            slack_score = best_task_coalition['avg_slack'] / horizon
            
            # Base Loading: Penalize over-concentrated departure from one base
            base_pen = 0.0
            for t_id in best_task_coalition['tugs']:
                b_id = tug_states[t_id]['b_id']
                if not routes[t_id]:
                    base_pen += (base_usage[b_id] / base_caps[abs(b_id)-1])

            score = (10.0 * (1.1 - rsi)) + (4.0 * urgency) + (3.0 * slack_score) - (0.0001 * min_task_cost) - (1.5 * base_pen)
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_task_coalition['tugs'],
                    task_id=tid,
                    start_time=best_task_coalition['start']
                )

    return best_op, {}