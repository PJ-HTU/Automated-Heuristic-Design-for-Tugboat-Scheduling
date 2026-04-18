from src.problems.mtrsp_md.components import *
import math

def robust_regret_priority_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatiotemporal Regret-Based Heuristic.
    
    Fixes feasibility by:
    1. Precise fuel accounting (subtracting old return leg, adding new transit and return).
    2. Strict base capacity tracking.
    3. Correct node indexing for multi-base return (n - b).
    4. Comprehensive time-window and planning horizon validation.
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

    # 2. Identify Candidates
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Precise State Reconstruction
    tug_states = []
    # base_id are -1, -2... base_caps indices are 0, 1...
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Timing (use stored start time for consistency)
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'active': len(routes[k]) > 0
        })

    # 4. Evaluate Tasks
    task_proposals = []
    search_scope = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])[:30]

    for tid in search_scope:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # C7: Base Departure Capacity
            if not tug['active'] and base_usage[b_id] >= base_caps[abs(b_id)-1]:
                continue
            
            # Distance to Task
            tk_in_key = f"{tug['node']}_{tid}"
            if tk_in_key not in time_matrix: continue
            
            # C10/C12: Timing
            arr_time = tug['time'] + time_matrix[tk_in_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # C11: Planning Horizon & Return to Home Base (n - b)
            dest_node = num_tasks - b_id 
            tk_out_key = f"{tid}_{dest_node}"
            if tk_out_key not in time_matrix: continue
            
            ret_time = time_matrix[tk_out_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # C14: Precise Fuel Check
            # Fuel used = Current Fuel + Travel to Task + Service + Return to Base
            # We must subtract any "old" return leg fuel if the tug was already active
            fuel_to_task = time_matrix[tk_in_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = ret_time * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = tug['fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_projected_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': fuel_to_task + fuel_service
            })

        if not feasible_tugs: continue
        
        # Greedy Coalition Building for Regret calculation
        feasible_tugs.sort(key=lambda x: (x['arr'], x['cost']))
        
        options = []
        for i in range(len(feasible_tugs)):
            coalition, total_hp, max_arr = [], 0.0, 0.0
            for j in range(i, len(feasible_tugs)):
                t = feasible_tugs[j]
                coalition.append(t['id'])
                total_hp += t['hp']
                max_arr = max(max_arr, t['arr'])
                if total_hp >= task_hp_req[t_idx]:
                    if len(coalition) <= task_max_vessels[t_idx]:
                        s_time = max(max_arr, task_tw_lower[t_idx])
                        # Score: Time is the primary bottleneck
                        options.append({'tugs': coalition[:], 'start': s_time})
                    break
        
        if options:
            options.sort(key=lambda x: (x['start'], len(x['tugs'])))
            best = options[0]
            # Regret: Difference in start time between best and second best coalition
            regret = (options[1]['start'] - best['start']) if len(options) > 1 else 1.0
            
            # Priority: High regret and nearing time window deadline
            urgency = 1.0 / (task_tw_upper[t_idx] - best['start'] + 0.1)
            priority = regret * 10.0 + urgency * 50.0
            
            task_proposals.append({
                'priority': priority,
                'op': AppendTaskOperator(best['tugs'], tid, best['start'])
            })

    if not task_proposals:
        return None, {}

    # 5. Return the highest priority feasible operator
    task_proposals.sort(key=lambda x: x['priority'], reverse=True)
    return task_proposals[0]['op'], {}