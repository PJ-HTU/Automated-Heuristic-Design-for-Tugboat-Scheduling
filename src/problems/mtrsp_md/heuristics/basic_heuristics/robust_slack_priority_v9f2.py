from src.problems.mtrsp_md.components import Solution, AppendTaskOperator
import math

def robust_slack_priority_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Slack Priority Heuristic (RSPH).
    Prioritizes feasibility by strictly simulating fuel and time propagation 
    for the entire route including the return-to-base leg.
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

    # 3. Pre-calculate current state of each tugboat accurately
    tug_states = []
    # Count how many tugboats are already dispatched from each base
    base_usage = {}
    for b_idx in range(1, problem_state['num_bases'] + 1):
        base_usage[-b_idx] = 0
        
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = home_base
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = home_base
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                
                # Start time is determined by arrival or TW
                start_t = max(curr_time + travel_t, task_start_times[tid])
                
                # Service fuel
                curr_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                curr_time = start_t + task_durations[t_idx]
                prev_node = tid
        
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'home_base': home_base, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by deadline and duration to prioritize hard-to-fit tasks
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted:
        t_idx = tid - 1
        candidates = []
        
        for tug in tug_states:
            k = tug['id']
            
            # C7/C8: Base Capacity Check (only if tugboat is starting its first task)
            if not routes[k]:
                if base_usage[tug['home_base']] >= base_caps[abs(tug['home_base']) - 1]:
                    continue
            
            # C12/C13: Time Propagation & C10: Time Window
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arrival_at_task = tug['time'] + time_matrix[travel_key]
            earliest_start = max(arrival_at_task, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            # C11 & C4: Return to Home Base Feasibility
            dest_node = num_tasks + abs(tug['home_base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            finish_time = earliest_start + task_durations[t_idx]
            return_arrival = finish_time + time_matrix[return_key]
            
            if return_arrival > horizon:
                continue
                
            # C14: Fuel Constraint (Total including previous route + new task + return)
            added_fuel = (time_matrix[travel_key] * tug_betas[k] * tug['hp'] + 
                          task_durations[t_idx] * tug_alphas[k] * tug['hp'] + 
                          time_matrix[return_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + added_fuel > tug['fuel_cap']:
                continue
            
            # Scoring candidate tugboat for this task
            efficiency = tug['hp'] / (added_fuel + 0.1)
            candidates.append({
                'id': k, 'start': earliest_start, 'hp': tug['hp'], 
                'efficiency': efficiency, 'is_new': (not routes[k])
            })

        if not candidates: continue
        
        # Greedy Coalition Building: prioritize earliest arrival and HP matching
        candidates.sort(key=lambda x: (x['start'], -x['efficiency']))
        
        selected_tugs = []
        current_hp = 0.0
        sync_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            sync_start = max(sync_start, cand['start'])
            
            if current_hp >= task_hp_req[t_idx]:
                break
        
        # Final Feasibility Validation for the Coalition
        if (current_hp >= task_hp_req[t_idx] and 
            len(selected_tugs) <= task_max_vessels[t_idx] and 
            sync_start <= task_tw_upper[t_idx]):
            
            # Score this task-coalition assignment
            # 1. Urgency (Deadline)
            # 2. HP Waste (Total HP vs Required)
            # 3. Travel Cost (Implicit in candidates selection)
            urgency = 1.0 / (task_tw_upper[t_idx] - sync_start + 1.0)
            hp_waste = current_hp - task_hp_req[t_idx]
            
            # Penalty for using new tugboats if base is near capacity
            base_penalty = 0.0
            for st in selected_tugs:
                if st['is_new']:
                    hb = tug_bases[st['id']]
                    base_penalty += (base_usage[hb] / base_caps[abs(hb)-1])

            score = (200.0 * urgency) - (0.5 * hp_waste) - (10.0 * base_penalty)
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=[t['id'] for t in selected_tugs],
                    task_id=tid,
                    start_time=sync_start
                )

    return best_op, {}