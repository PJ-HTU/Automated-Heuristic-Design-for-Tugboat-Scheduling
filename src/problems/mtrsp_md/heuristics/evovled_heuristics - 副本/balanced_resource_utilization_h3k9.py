from src.problems.mtrsp_md.components import *
import math

def balanced_resource_utilization_h3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource Utilization Heuristic (BRUH).
    
    Improves stability by:
    1. Normalizing scoring components to instance-specific scales.
    2. Incorporating 'Fuel Slack' and 'Base Proximity' into tugboat selection.
    3. Using a multi-factor priority index (Temporal, Spatial, and Resource).
    """
    
    # 1. Extract environment parameters
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_k = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    EPS = 1e-6

    # 2. Monitor Base Usage
    base_usage = {-(b+1): 0 for b in range(num_bases)}
    for k in range(num_tugboats):
        if sol.routes[k]:
            base_usage[tug_base_map[k]] += 1

    # 3. Precise Tugboat State Tracking
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        total_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if sol.routes[k]:
            prev_node = str(home_base)
            for tid in sol.routes[k]:
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                total_fuel += t_travel * tug_beta[k] * tug_hp[k]
                start_t = sol.task_start_times[tid]
                duration = task_durations[tid-1]
                total_fuel += duration * tug_alpha[k] * tug_hp[k]
                curr_time = start_t + duration
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'node': curr_node,
            'time': curr_time,
            'fuel_consumed': total_fuel,
            'base': home_base,
            'is_active': len(sol.routes[k]) > 0
        })

    # 4. Evaluate Uncompleted Tasks
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    
    if not uncompleted:
        return None, {}

    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        potential_tugs = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            
            if not state['is_active']:
                b_idx = abs(state['base']) - 1
                if base_usage[state['base']] >= base_caps[b_idx]:
                    continue
            
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix:
                continue
            
            t_travel = time_matrix[travel_key]
            arr_time = state['time'] + t_travel
            if arr_time > task_tw_upper[t_idx] + EPS:
                continue
            
            dest_node = num_tasks + abs(state['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix:
                continue
            
            actual_start = max(arr_time, task_tw_lower[t_idx])
            finish_time = actual_start + task_durations[t_idx]
            t_return = time_matrix[return_key]
            arrival_at_base = finish_time + t_return
            
            if arrival_at_base > horizon + EPS:
                continue
            
            fuel_needed = (t_travel * tug_beta[k] * tug_hp[k] +
                           task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                           t_return * tug_beta[k] * tug_hp[k])
            
            if state['fuel_consumed'] + fuel_needed > tug_fuel_cap[k] + EPS:
                continue
            
            # Feature engineering for tugboat selection
            fuel_slack = (tug_fuel_cap[k] - (state['fuel_consumed'] + fuel_needed)) / tug_fuel_cap[k]
            potential_tugs.append({
                'id': k,
                'earliest_start': actual_start,
                'hp': tug_hp[k],
                'fuel_slack': fuel_slack,
                'total_travel': t_travel + t_return
            })
            
        if not potential_tugs:
            continue
        
        # Sort tugboats by a balance of time efficiency and resource preservation
        potential_tugs.sort(key=lambda x: (x['earliest_start'], 1.0 - x['fuel_slack'], x['total_travel']))
        
        current_group = []
        group_hp = 0.0
        group_earliest_start = 0.0
        
        for tug in potential_tugs:
            current_group.append(tug['id'])
            group_hp += tug['hp']
            group_earliest_start = max(group_earliest_start, tug['earliest_start'])
            
            if group_hp >= task_min_hp[t_idx] - EPS:
                if len(current_group) <= task_max_k[t_idx]:
                    all_can_return = True
                    for k_id in current_group:
                        dest_node = num_tasks + abs(tug_base_map[k_id])
                        ret_time = group_earliest_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"]
                        if ret_time > horizon + EPS:
                            all_can_return = False
                            break
                    
                    if all_can_return:
                        # Normalized Scoring
                        # 1. Temporal: How tight is the window?
                        window_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
                        temporal_urgency = 1.0 - (window_width / horizon)
                        
                        # 2. Spatial: How many tugboats can reach this task? (Scarcity)
                        reachability = len(potential_tugs) / num_tugboats
                        spatial_priority = 1.0 - reachability
                        
                        # 3. Efficiency: How early can we start relative to the horizon?
                        time_efficiency = 1.0 - (group_earliest_start / horizon)
                        
                        # Weighted score for stability
                        score = (temporal_urgency * 0.45) + (spatial_priority * 0.35) + (time_efficiency * 0.20)
                        
                        task_candidates.append({
                            'op': AppendTaskOperator(current_group, tid, group_earliest_start),
                            'score': score
                        })
                break
            if len(current_group) >= task_max_k[t_idx]:
                break

    if not task_candidates:
        return None, {}

    # 5. Final selection
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}