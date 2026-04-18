from src.problems.mtrsp_md.components import *
import math

def lookahead_slack_efficiency_r8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Lookahead Slack & Efficiency Heuristic (LSEH).
    Focuses on temporal slack preservation and efficient horsepower matching.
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

    # 3. Pre-calculate Tugboat Status and Base Loads
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Tasks based on Slack and Compatibility
    best_op = None
    max_selection_score = -float('inf')
    
    # Sort tasks by earlist deadline to focus search
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted:
        t_idx = tid - 1
        potential_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # Basic feasibility
            if start_time > task_tw_upper[t_idx]: continue
            
            ret_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug['fuel_cap']:
                continue
                
            if start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon:
                continue

            # Calculate "Slack Consumption": how much of the window is used by arriving
            slack_ratio = (start_time - task_tw_lower[t_idx]) / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
            
            potential_tugs.append({
                'id': k, 'start': start_time, 'hp': tug['hp'], 
                'cost': f_travel + f_service, 'slack_ratio': slack_ratio
            })

        if not potential_tugs: continue
        
        # Build Coalition: Greedy approach based on start time and HP efficiency
        potential_tugs.sort(key=lambda x: (x['start'], x['cost'] / x['hp']))
        
        current_hp = 0.0
        selected_tugs = []
        sync_start = task_tw_lower[t_idx]
        
        for pt in potential_tugs:
            selected_tugs.append(pt)
            current_hp += pt['hp']
            sync_start = max(sync_start, pt['start'])
            
            if current_hp >= task_hp_req[t_idx]:
                break
        
        # Validate Coalition
        if current_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Re-check sync_start against deadline for all members
        if sync_start > task_tw_upper[t_idx]:
            continue

        # 5. Scoring the Task-Coalition Pairing
        # Goal: High urgency, high HP-efficiency, low base-congestion
        avg_slack = sum(t['slack_ratio'] for t in selected_tugs) / len(selected_tugs)
        total_fuel = sum(t['cost'] for t in selected_tugs)
        
        # Urgency: Tasks near their deadline
        temporal_urgency = 1.0 / (task_tw_upper[t_idx] - sync_start + 0.5)
        
        # Resource Matching: Don't waste massive tugs on small tasks unless necessary
        hp_efficiency = task_hp_req[t_idx] / (current_hp + 1.0)
        
        # Base Balance: Penalize using tugs from already busy bases
        base_load_penalty = 0.0
        for t in selected_tugs:
            if not routes[t['id']]:
                b_id = tug_bases[t['id']]
                base_load_penalty += base_usage[b_id] / base_caps[abs(b_id)-1]

        # Final Score Synthesis
        score = (15.0 * temporal_urgency) + (8.0 * hp_efficiency) - (2.0 * avg_slack) - (3.0 * base_load_penalty) - (total_fuel * 0.0005)
        
        if score > max_selection_score:
            max_selection_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}