from src.problems.mtrsp_md.components import *
import math

def adaptive_bottleneck_aware_greedy_r8w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Bottleneck-Aware Greedy (ABAG) Heuristic.
    
    This heuristic dynamically adjusts its prioritization based on instance-level
    statistics such as Resource Slack and Time Window Tightness. It focuses on
    minimizing the 'regret' of not scheduling a bottleneck task while 
    preserving base capacity.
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

    # Instance Statistics for Adaptation
    res_slack = problem_state.get('Resource Slack Index', 1.0)
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Tugboat Status and Base Load
    tug_states = []
    base_usage = {} # base_id -> count
    for b_id in range(-1, -problem_state['num_bases'] - 1, -1):
        base_usage[b_id] = 0

    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'in_field': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort by urgency (deadline) but consider a wider window for stability
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:20]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: only if tugboat hasn't started yet
            if not tug['in_field']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # Spatial-Temporal feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_needed = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_needed > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + (task_durations[t_idx] * tug_alphas[k] * tug['hp']),
                'in_field': tug['in_field'],
                'b_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # 5. Greedy Coalition Building
        # Sort tugboats by cost-efficiency and preference for already active tugs
        feasible_tugs.sort(key=lambda x: (not x['in_field'], x['cost'] / x['hp']))
        
        current_hp = 0.0
        selected_tugs = []
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Valid Coalition Found
        start_time = max(max_arr, task_tw_lower[t_idx])
        
        # 6. Scoring Logic (Adaptive)
        # Bottleneck: How many tugs can reach this task vs how many it needs
        hp_ratio = current_hp / task_hp_req[t_idx] if task_hp_req[t_idx] > 0 else 2.0
        availability_score = 1.0 / (len(feasible_tugs) / task_max_vessels[t_idx] + 0.1)
        
        # Urgency: Time remaining until deadline
        urgency = (horizon - task_tw_upper[t_idx]) / horizon
        
        # Efficiency: Fuel cost normalized by HP
        total_c_cost = sum(t['cost'] for t in selected_tugs)
        efficiency = total_c_cost / (current_hp + 1)
        
        # Base Preservation: Penalty for using new tugs from bases near capacity
        base_penalty = 0.0
        for st in selected_tugs:
            if not st['in_field']:
                b_idx = abs(st['b_id']) - 1
                base_penalty += (base_usage[st['b_id']] / base_caps[b_idx])

        # Adapt weights based on instance stats
        w_bottleneck = 10.0 if res_slack < 1.5 else 5.0
        w_urgency = 8.0 if tw_tightness < 0.3 else 4.0
        
        score = (w_bottleneck * availability_score) + \
                (w_urgency * urgency) - \
                (0.0005 * efficiency) - \
                (2.0 * base_penalty) - \
                (1.5 * hp_ratio)

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=start_time
            )

    return best_op, {}