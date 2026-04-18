from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatiotemporal_regret_adaptive_v4b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    SpatioTemporal Regret Adaptive Heuristic (STRA).
    
    This heuristic focuses on minimizing "regret" by identifying tasks that have 
    limited feasible tugboat options and prioritizing assignments that preserve 
    future routing flexibility.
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

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_at_base': not routes[k]
        })

    # 4. Preliminary Feasibility and Regret Calculation
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Departure Capacity
            if tug['is_at_base'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability & Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return Trip Check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel Check
            leg_fuel = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp'])
            total_fuel_needed = tug['fuel'] + leg_fuel + (ret_time * tug_betas[k] * tug['hp'])
            
            if total_fuel_needed > tug_fuel_cap[k]: continue
            
            feasible_for_task.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'start': start_time, 'fuel_inc': leg_fuel
            })
            
        if not feasible_for_task: continue
        
        # Sort by efficiency (fuel per HP per hour)
        feasible_for_task.sort(key=lambda x: x['fuel_inc'] / (x['hp'] + 1e-6))
        
        # Build best coalition for this task
        selected = []
        curr_hp = 0.0
        max_arr = 0.0
        for ft in feasible_for_task:
            if len(selected) >= task_max_vessels[t_idx]: break
            selected.append(ft)
            curr_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if curr_hp >= task_hp_req[t_idx]: break
            
        if curr_hp >= task_hp_req[t_idx]:
            sync_start = max(max_arr, task_tw_lower[t_idx])
            
            # Calculate Regret Estimate: Cost difference if we used the next best tugs
            # (Simplified as the marginal cost of the coalition)
            coalition_cost = sum(s['fuel_inc'] for s in selected)
            
            task_candidates.append({
                'tid': tid,
                'tugs': [s['id'] for s in selected],
                'start_time': sync_start,
                'cost': coalition_cost,
                'num_feasible': len(feasible_for_task),
                'hp_ratio': curr_hp / (task_hp_req[t_idx] + 1e-6),
                'urgency': (task_tw_upper[t_idx] - sync_start) / (horizon + 1e-6)
            })

    if not task_candidates:
        return None, {}

    # 5. Global Scoring Strategy
    # We want tasks with:
    # - Low 'num_feasible' (High scarcity)
    # - Low 'urgency' (Close to deadline)
    # - Low 'cost' (Efficient)
    
    best_op = None
    best_score = -float('inf')
    
    for cand in task_candidates:
        # Scarcity Factor: High priority for tasks few tugs can reach
        scarcity_score = 20.0 / (cand['num_feasible'] + 1.0)
        
        # Urgency Factor: Exponential weight as deadline approaches
        urgency_score = 10.0 * math.exp(-3.0 * cand['urgency'])
        
        # Efficiency Factor: Normalized by task size
        efficiency_score = -1.0 * (cand['cost'] / (sum(tug_hp)/num_tugboats * 10.0))
        
        # Resource Balancing: Prefer tasks that use tugboats optimally (hp_ratio close to 1)
        balance_score = -5.0 * (cand['hp_ratio'] - 1.0)
        
        total_score = scarcity_score + urgency_score + efficiency_score + balance_score
        
        if total_score > best_score:
            best_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=cand['tugs'],
                task_id=cand['tid'],
                start_time=cand['start_time']
            )

    return best_op, {}