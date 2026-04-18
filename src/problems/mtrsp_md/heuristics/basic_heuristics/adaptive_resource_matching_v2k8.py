from src.problems.mtrsp_md.components import *
import math

def adaptive_resource_matching_v2k8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Resource Matching Heuristic (ARMH).
    
    Improves stability by:
    1. Implementing a 'Power-Fit' logic to prevent HP over-allocation.
    2. Dynamically adjusting task priority based on temporal overlap density.
    3. Accounting for base dispatch exhaustion through a capacity-aware penalty.
    4. Using a multi-stage tie-breaking mechanism for tugboat groups.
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
    
    # Instance Statistics for scaling
    overlap_density = problem_state.get('Task Overlap Density', 1.0)
    
    EPS = 1e-6

    # 2. Track Base Usage and Tugboat States
    base_usage = {b_id: 0 for b_id in range(-num_bases, 0)}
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

    # 3. Identify Uncompleted Tasks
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
            
            # Check base capacity for new departures
            if not state['is_active']:
                b_idx = abs(state['base']) - 1
                if base_usage[state['base']] >= base_caps[b_idx]:
                    continue
            
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix:
                continue
            
            t_travel = time_matrix[travel_key]
            arr_time = state['time'] + t_travel
            
            # Feasibility Check
            if arr_time > task_tw_upper[t_idx] + EPS:
                continue
            
            dest_node = num_tasks + abs(state['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix:
                continue
            
            actual_start = max(arr_time, task_tw_lower[t_idx])
            finish_time = actual_start + task_durations[t_idx]
            t_return = time_matrix[return_key]
            
            if finish_time + t_return > horizon + EPS:
                continue
            
            fuel_needed = (t_travel * tug_beta[k] * tug_hp[k] +
                           task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                           t_return * tug_beta[k] * tug_hp[k])
            
            if state['fuel_consumed'] + fuel_needed > tug_fuel_cap[k] + EPS:
                continue
            
            # Calculate tugboat fit metrics
            # We prefer tugboats that are already active to save base capacity
            # We prefer tugboats whose HP is closer to the task requirement (if single)
            potential_tugs.append({
                'id': k,
                'earliest_start': actual_start,
                'hp': tug_hp[k],
                'is_active': state['is_active'],
                'base_load': base_usage[state['base']] / base_caps[abs(state['base'])-1]
            })
            
        if not potential_tugs:
            continue
        
        # Sort tugboats: 
        # 1. Earliest possible start
        # 2. Prefer active tugboats to conserve base capacity
        # 3. Smaller HP first (save big tugboats for high-HP tasks)
        potential_tugs.sort(key=lambda x: (x['earliest_start'], not x['is_active'], x['hp']))
        
        current_group = []
        group_hp = 0.0
        group_earliest_start = 0.0
        
        for tug in potential_tugs:
            current_group.append(tug['id'])
            group_hp += tug['hp']
            group_earliest_start = max(group_earliest_start, tug['earliest_start'])
            
            if group_hp >= task_min_hp[t_idx] - EPS:
                if len(current_group) <= task_max_k[t_idx]:
                    # Final return-to-base check for the whole group
                    all_can_return = True
                    for k_id in current_group:
                        dest_node = num_tasks + abs(tug_base_map[k_id])
                        if group_earliest_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon + EPS:
                            all_can_return = False
                            break
                    
                    if all_can_return:
                        # --- SCORING LOGIC ---
                        # 1. Slack: How much time is left before window closes
                        slack = task_tw_upper[t_idx] - group_earliest_start
                        slack_factor = 1.0 / (1.0 + slack)
                        
                        # 2. Resource Efficiency: HP Waste
                        hp_waste = (group_hp - task_min_hp[t_idx]) / (task_min_hp[t_idx] + 1)
                        
                        # 3. Congestion: Priority to tasks in high overlap areas
                        congestion_factor = overlap_density 
                        
                        # 4. Base Preservation: Penalty for using bases near capacity
                        base_penalty = sum(base_usage[tug_base_map[kid]] / base_caps[abs(tug_base_map[kid])-1] for kid in current_group) / len(current_group)

                        # Weighted Score (Robustly tuned)
                        score = (slack_factor * 0.50) + (congestion_factor * 0.20) - (hp_waste * 0.15) - (base_penalty * 0.15)
                        
                        task_candidates.append({
                            'op': AppendTaskOperator(current_group, tid, group_earliest_start),
                            'score': score
                        })
                break
            if len(current_group) >= task_max_k[t_idx]:
                break

    if not task_candidates:
        return None, {}

    # Sort by score descending
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}