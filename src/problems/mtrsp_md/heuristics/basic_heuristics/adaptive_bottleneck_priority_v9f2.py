from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def adaptive_bottleneck_priority_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Bottleneck Priority (ABP) Heuristic.
    
    Improves stability by dynamically assessing both resource scarcity and 
    temporal overlap. It uses normalized scoring to handle various instance scales
    and prioritizes tasks with the fewest feasible assignment options.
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

    # 3. Calculate Tugboat Status
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(problem_state['num_bases'])}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k]
        })

    # 4. Evaluate Tasks with Refined Bottleneck Logic
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new departures
            if len(routes[k]) == 0 and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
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
            end_time = start_time + task_durations[t_idx]
            if end_time + ret_time > horizon: continue
            
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_req - (ret_time * tug_betas[k] * tug['hp']), # Cost to add this task
                'slack': horizon - (end_time + ret_time)
            })

        if not feasible_tugs: continue
        
        # Determine best coalition for this specific task
        feasible_tugs.sort(key=lambda x: (x['cost'] / (x['hp'] + 0.1)))
        
        best_coalition = None
        min_cost = float('inf')
        
        # Heuristic search for coalition: try small groups first
        found_coalition = False
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            # Check combinations of the most efficient tugs
            for combo in combinations(feasible_tugs[:8], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                total_c = sum(c['cost'] for c in combo)
                if total_c < min_cost:
                    min_cost = total_c
                    best_coalition = {
                        'tugs': [c['id'] for c in combo],
                        'start': sync_start,
                        'avg_slack': sum(c['slack'] for c in combo) / r,
                        'num_feasible': len(feasible_tugs)
                    }
                    found_coalition = True
            if found_coalition: break # Prefer smaller groups for resource conservation

        if best_coalition:
            # SCORING LOGIC
            # 1. Scarcity: Tasks with fewer feasible tugs are prioritized (Max 10)
            scarcity_score = 10.0 / (best_coalition['num_feasible'] + 0.5)
            
            # 2. Urgency: Normalized by horizon
            urgency = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) / horizon
            urgency_score = 1.0 / (urgency + 0.05)
            
            # 3. Efficiency: Fuel per HP
            efficiency_score = 1.0 / (min_cost / (task_hp_req[t_idx] + 1.0) + 1.0)
            
            # 4. Temporal Position: Earlier tasks first to keep future flexible
            time_score = (horizon - best_coalition['start']) / horizon

            total_score = (7.0 * scarcity_score) + (4.0 * urgency_score) + (2.0 * time_score) + (1.5 * efficiency_score)
            
            task_candidates.append((total_score, tid, best_coalition))

    if not task_candidates:
        return None, {}

    # Pick the best task based on the composite score
    task_candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_tid, best_coal = task_candidates[0]

    return AppendTaskOperator(
        tugboat_ids=best_coal['tugs'],
        task_id=best_tid,
        start_time=best_coal['start']
    ), {}