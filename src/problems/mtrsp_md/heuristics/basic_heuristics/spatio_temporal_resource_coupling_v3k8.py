from src.problems.mtrsp_md.components import *
import math

def spatio_temporal_resource_coupling_v3k8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Resource Coupling (STRC) Heuristic.
    
    This heuristic selects tasks based on a coupling index that balances 
    task urgency, resource scarcity (tugboat availability), and 
    geographic base-balancing.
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

    # 3. Calculate Tugboat and Base States
    tug_states = []
    base_counts = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_counts[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                curr_fuel += (travel_time * tug_betas[k] * tug_hp[k])
                curr_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Tasks using Coupling Score
    best_op = None
    max_coupling_score = -float('inf')
    
    # Pre-calculate global task urgency
    urgencies = {}
    for tid in uncompleted:
        idx = tid - 1
        # Normalize urgency by horizon
        urgencies[tid] = 1.0 - (task_tw_upper[idx] / horizon)

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity constraint check
            if not routes[k] and base_counts[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Spatial reachability
            edge_key = f"{tug['node']}_{tid}"
            if edge_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[edge_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path feasibility (Planning horizon & Fuel)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            total_duration = task_durations[t_idx]
            ret_time = time_matrix[ret_key]
            
            if early_start + total_duration + ret_time > horizon: continue
            
            # Fuel Consumption Calculation
            fuel_to = time_matrix[edge_key] * tug_betas[k] * tug['hp']
            fuel_serv = total_duration * tug_alphas[k] * tug['hp']
            fuel_back = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + fuel_to + fuel_serv + fuel_back > tug['fuel_cap']: continue
            
            feasible_tugs.append({
                'id': k, 
                'arr': arr_time, 
                'hp': tug['hp'], 
                'base': tug['b_id'],
                'marginal_fuel': fuel_to + fuel_serv,
                'is_new_dispatch': 1 if not routes[k] else 0
            })

        if not feasible_tugs: continue

        # Collaborative Coalition Building (Greedy HP fulfillment)
        # Prioritize tugs already out of base, then by earliest arrival
        feasible_tugs.sort(key=lambda x: (x['is_new_dispatch'], x['arr']))
        
        selected_tugs = []
        acc_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if acc_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Check if coalition satisfies requirements
        if acc_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue

        # 5. Composite Scoring Logic
        # A. Resource Scarcity (How many tugs were capable of doing this?)
        scarcity = 1.0 / (len(feasible_tugs) + 0.5)
        
        # B. Temporal Tightness
        actual_start = max(max_arr, task_tw_lower[t_idx])
        slack = (task_tw_upper[t_idx] - actual_start) / horizon
        tightness = 1.0 / (slack + 0.1)
        
        # C. Geometric Efficiency (Average travel time)
        avg_travel = sum(time_matrix[f"{tug_states[t['id']]['node']}_{tid}"] for t in selected_tugs) / len(selected_tugs)
        efficiency = 1.0 - (avg_travel / horizon)
        
        # D. Base Balance Factor
        # Reward using tugboats from bases with high remaining capacity
        balance_bonus = 0.0
        for t in selected_tugs:
            if t['is_new_dispatch']:
                b_idx = abs(t['base']) - 1
                rem_cap_ratio = 1.0 - (base_counts[t['base']] / base_caps[b_idx])
                balance_bonus += rem_cap_ratio

        # Final score synthesis with weighted components
        coupling_score = (15.0 * scarcity) + (10.0 * urgencies[tid]) + (8.0 * tightness) + \
                         (5.0 * efficiency) + (3.0 * balance_bonus)
        
        if coupling_score > max_coupling_score:
            max_coupling_score = coupling_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}