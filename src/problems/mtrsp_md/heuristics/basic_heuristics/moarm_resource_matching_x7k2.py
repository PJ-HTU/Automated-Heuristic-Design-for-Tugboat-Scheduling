from src.problems.mtrsp_md.components import *
import math

def moarm_resource_matching_x7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Objective Adaptive Resource Matching (MOARM).
    
    This heuristic synthesizes spatio-temporal efficiency with a resource-scarcity
    index (RSI) and a base-balancing mechanism. It specifically targets tasks 
    that are geographically isolated or have tight time windows while ensuring 
    tugboat fuel and base capacity constraints are handled proactively.
    """
    
    # 1. Data Extraction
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

    # 3. Calculate Tugboat and Base States
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'max_fuel': tug_fuel_cap[k]
        })

    # 4. Global Statistics for Normalization
    avg_hp_req = sum(task_hp_req) / num_tasks
    
    # 5. Candidate Evaluation
    best_op = None
    max_priority = -float('inf')
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity Constraint
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability Check
            leg1_key = f"{tug['node']}_{tid}"
            if leg1_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[leg1_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return-to-Base Check (Post-Service)
            dest_node = num_tasks + abs(tug['b_id'])
            leg2_key = f"{tid}_{dest_node}"
            if leg2_key not in time_matrix: continue
            
            total_time = start_time + task_durations[t_idx] + time_matrix[leg2_key]
            if total_time > horizon: continue
            
            # Fuel Constraint
            f_leg1 = time_matrix[leg1_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_leg2 = time_matrix[leg2_key] * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_leg1 + f_service + f_leg2 > tug['max_fuel']:
                continue
            
            feasible_tugs.append({
                'id': k, 'arr': arr_time, 'hp': tug['hp'], 
                'travel_cost': f_leg1, 'total_f': f_leg1 + f_service + f_leg2
            })

        if not feasible_tugs: continue

        # Sort tugs by a mix of arrival time and fuel efficiency per HP
        feasible_tugs.sort(key=lambda x: (x['arr'], x['travel_cost'] / (x['hp'] + 1)))
        
        # Build Coalition
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring Logic
        actual_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Temporal Tightness: Tasks nearing their deadline
        time_slack = (task_tw_upper[t_idx] - actual_start) / horizon
        temporal_score = 1.0 / (time_slack + 0.05)
        
        # 2. Resource Scarcity Index (RSI): How many tugs can actually do this?
        rsi_score = 15.0 / (len(feasible_tugs) + 1)
        
        # 3. Efficiency: Fuel consumption per HP provided
        total_fuel_inc = sum(t['travel_cost'] for t in selected_tugs)
        efficiency_score = 10.0 * (current_hp / (total_fuel_inc + 1.0))
        
        # 4. Base Load Balancing: Discourage pulling from saturated bases
        balance_penalty = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                usage_ratio = base_usage[tug_bases[k_id]] / base_caps[b_idx]
                balance_penalty += 5.0 * (usage_ratio ** 2)

        # 5. Task Importance: Favor higher HP tasks that are harder to group
        size_bonus = (task_hp_req[t_idx] / avg_hp_req) * 2.0

        final_priority = temporal_score + rsi_score + efficiency_score + size_bonus - balance_penalty
        
        if final_priority > max_priority:
            max_priority = final_priority
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}