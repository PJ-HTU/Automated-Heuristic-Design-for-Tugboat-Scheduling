from src.problems.mtrsp_md.components import *
import math

def adaptive_resource_priority_m8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Resource Priority Heuristic (ARPH).
    
    Improvements for Stability:
    1. Opportunity Cost: Penalizes using tugboats that are the only ones capable of reaching other tasks.
    2. Base Pressure: Factors in remaining base capacity to prevent early base exhaustion.
    3. HP Matching: Minimizes 'over-kill' by not wastefully assigning high-HP tugboats to low-HP tasks.
    4. Time Window Slack: Uses a more robust normalized slack calculation.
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

    # 2. Track Base Usage and Tugboat States
    base_usage = {-(b+1): 0 for b in range(num_bases)}
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        total_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in sol.routes[k]:
                t_travel = time_matrix.get(f"{prev_node}_{tid}", 0.0)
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

    # 3. Identify Uncompleted Tasks and their Reachability
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    # Pre-calculate how many tugboats can reach each uncompleted task (Scarcity metric)
    task_reachability = {}
    for tid in uncompleted:
        reach_count = 0
        for k in range(num_tugboats):
            state = tug_states[k]
            if f"{state['node']}_{tid}" in time_matrix:
                reach_count += 1
        task_reachability[tid] = reach_count

    # 4. Core Heuristic Selection Logic
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        potential_tugs = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            
            # Base Capacity Constraint
            if not state['is_active']:
                b_idx = abs(state['base']) - 1
                if base_usage[state['base']] >= base_caps[b_idx]:
                    continue
            
            # Time and Fuel Feasibility
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            arr_time = state['time'] + t_travel
            if arr_time > task_tw_upper[t_idx] + EPS: continue
            
            actual_start = max(arr_time, task_tw_lower[t_idx])
            finish_time = actual_start + task_durations[t_idx]
            
            dest_node = num_tasks + abs(state['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            t_return = time_matrix[return_key]
            
            if finish_time + t_return > horizon + EPS: continue
            
            fuel_needed = (t_travel * tug_beta[k] * tug_hp[k] +
                           task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                           t_return * tug_beta[k] * tug_hp[k])
            
            if state['fuel_consumed'] + fuel_needed > tug_fuel_cap[k] + EPS: continue
            
            # HP Efficiency: avoid using huge tugboats for tiny tasks if possible
            hp_efficiency = task_min_hp[t_idx] / tug_hp[k] if tug_hp[k] > 0 else 0
            
            potential_tugs.append({
                'id': k,
                'earliest_start': actual_start,
                'hp': tug_hp[k],
                'hp_eff': hp_efficiency,
                'base': state['base']
            })
            
        if not potential_tugs:
            continue
        
        # Sort tugboats: prioritize early start, then HP efficiency, then base capacity preservation
        potential_tugs.sort(key=lambda x: (x['earliest_start'], -x['hp_eff']))
        
        # Form the best group for this task
        current_group = []
        group_hp = 0.0
        group_earliest_start = 0.0
        
        for tug in potential_tugs:
            current_group.append(tug['id'])
            group_hp += tug['hp']
            group_earliest_start = max(group_earliest_start, tug['earliest_start'])
            
            if group_hp >= task_min_hp[t_idx] - EPS:
                if len(current_group) <= task_max_k[t_idx]:
                    # Final feasibility check for the group (synchronization)
                    all_can_return = True
                    for k_id in current_group:
                        dest_node = num_tasks + abs(tug_base_map[k_id])
                        if group_earliest_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon + EPS:
                            all_can_return = False
                            break
                    
                    if all_can_return:
                        # Multi-factor scoring for algorithm stability
                        # 1. Temporal Urgency (0 to 1): tasks ending soon
                        urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
                        
                        # 2. Resource Scarcity (0 to 1): few tugboats can reach this
                        scarcity = 1.0 - (task_reachability[tid] / num_tugboats)
                        
                        # 3. Base Pressure (0 to 1): favor bases with more remaining slots
                        b_id = tug_base_map[current_group[0]]
                        b_idx = abs(b_id) - 1
                        remaining_base_ratio = 1.0 - (base_usage[b_id] / base_caps[b_idx])
                        
                        # Composite Score
                        score = (urgency * 0.40) + (scarcity * 0.40) + (remaining_base_ratio * 0.20)
                        
                        task_candidates.append({
                            'op': AppendTaskOperator(current_group, tid, group_earliest_start),
                            'score': score
                        })
                break
            if len(current_group) >= task_max_k[t_idx]:
                break

    # 5. Select best candidate
    if not task_candidates:
        return None, {}

    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}