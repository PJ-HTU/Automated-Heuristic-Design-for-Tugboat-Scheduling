from src.problems.mtrsp_md.components import *
import math

def robust_regret_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatio-Temporal Regret Heuristic.
    Focuses on strict feasibility by correctly accounting for return-to-base fuel/time 
    and base capacity constraints.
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

    # 3. Pre-calculate Base Usage and Current Tugboat Stats
    # base_id is negative (-1, -2, ...). Mapping to 0-indexed capacity list: abs(b_id) - 1
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        if routes[k]:
            base_usage[tug_bases[k]] += 1

    # Pre-calculate current state (fuel, time, last_node) for each tugboat
    # This state represents the tugboat AFTER its last assigned task but BEFORE returning to base.
    tug_current_states = []
    for k in range(num_tugboats):
        k_base = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(k_base)
        
        if routes[k]:
            prev_node = str(k_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_current_states.append({
            'node': curr_node,
            'time': curr_time,
            'fuel': curr_fuel
        })

    # 4. Evaluate Proposals
    task_proposals = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            state = tug_current_states[k]
            k_base = tug_bases[k]
            
            # Base Capacity check: If tugboat is not yet used, check if its base has room
            if not routes[k] and base_usage[k_base] >= base_caps[abs(k_base)-1]:
                continue
            
            # Travel to new task
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_t = time_matrix[travel_key]
            arrival_at_task = state['time'] + travel_t
            start_time = max(arrival_at_task, task_tw_lower[t_idx])
            
            # Time Window & Horizon Check
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            if start_time + task_durations[t_idx] > horizon + 1e-6: continue
            
            # Return to Base Check (Must always be able to get home)
            dest_node = num_tasks + abs(k_base)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_t = time_matrix[return_key]
            if start_time + task_durations[t_idx] + return_t > horizon + 1e-6: continue
            
            # Fuel Check (Total: existing + travel_to_task + service + return_to_base)
            fuel_needed = (travel_t * tug_betas[k] * tug_hp[k]) + \
                          (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                          (return_t * tug_betas[k] * tug_hp[k])
            
            if state['fuel'] + fuel_needed > tug_fuel_cap[k] + 1e-6: continue
            
            feasible_tugs.append({
                'id': k,
                'hp': tug_hp[k],
                'start_time': start_time,
                'fuel_inc': fuel_needed - (return_t * tug_betas[k] * tug_hp[k]), # marginal cost
                'return_t': return_t
            })

        # Check if task can be completed (HP and Vessel count)
        if not feasible_tugs: continue
        
        # Sort tugs by fuel efficiency and soonest availability
        feasible_tugs.sort(key=lambda x: (x['start_time'], x['fuel_inc']))
        
        selected_tugs = []
        total_hp = 0.0
        max_start = 0.0
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            total_hp += ft['hp']
            max_start = max(max_start, ft['start_time'])
            if total_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        if total_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
            # Re-check start time feasibility for the whole coalition
            final_start = max(max_start, task_tw_lower[t_idx])
            if final_start <= task_tw_upper[t_idx]:
                # Regret calculation: difference between best and second best tug (simplified)
                cost = sum(t['fuel_inc'] for t in selected_tugs)
                task_proposals.append({
                    'tid': tid,
                    'tugs': [t['id'] for t in selected_tugs],
                    'start_time': final_start,
                    'cost': cost,
                    'urgency': task_tw_upper[t_idx] - final_start
                })

    if not task_proposals:
        return None, {}

    # 5. Select best task based on urgency (Smallest Slack) and Cost
    # High priority to tasks that will soon be impossible to start
    task_proposals.sort(key=lambda x: (x['urgency'], x['cost']))
    best = task_proposals[0]

    return AppendTaskOperator(
        tugboat_ids=best['tugs'],
        task_id=best['tid'],
        start_time=best['start_time']
    ), {}