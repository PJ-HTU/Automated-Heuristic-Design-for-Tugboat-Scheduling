from src.problems.mtrsp_md.components import *
import math

def adaptive_multi_factor_priority_v2r8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Multi-Factor Priority Heuristic (AMFPH).
    
    Improves stability by:
    1. Implementing a Dynamic Tugboat Selection Index (DTSI) to prevent resource waste.
    2. Incorporating 'Base-Return Impact' into the spatial scoring.
    3. Balancing task urgency with resource efficiency to handle diverse constraints.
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
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                total_fuel += t_travel * tug_beta[k] * tug_hp[k]
                
                # Service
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
            
            # Base capacity check for new departures
            if not state['is_active']:
                b_idx = abs(state['base']) - 1
                if base_usage[state['base']] >= base_caps[b_idx]:
                    continue
            
            # Reachability
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix:
                continue
            
            t_travel = time_matrix[travel_key]
            arr_time = state['time'] + t_travel
            if arr_time > task_tw_upper[t_idx] + EPS:
                continue
            
            # Return-to-base feasibility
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
            
            # Fuel check
            fuel_needed = (t_travel * tug_beta[k] * tug_hp[k] +
                           task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                           t_return * tug_beta[k] * tug_hp[k])
            
            if state['fuel_consumed'] + fuel_needed > tug_fuel_cap[k] + EPS:
                continue
            
            # Selection Metric: Prefer tugs that minimize idle time and are "right-sized"
            # Penalty for using high HP tugs for low HP tasks if others are available
            hp_efficiency = min(tug_hp[k], task_min_hp[t_idx]) / tug_hp[k]
            idle_time = actual_start - state['time']
            
            potential_tugs.append({
                'id': k,
                'earliest_start': actual_start,
                'hp': tug_hp[k],
                'metric': (actual_start * 0.6) + (idle_time * 0.2) + ((1 - hp_efficiency) * 0.2 * horizon)
            })
            
        if not potential_tugs:
            continue
        
        # Sort potential tugs by the custom metric
        potential_tugs.sort(key=lambda x: x['metric'])
        
        current_group = []
        group_hp = 0.0
        group_earliest_start = 0.0
        
        for tug in potential_tugs:
            current_group.append(tug['id'])
            group_hp += tug['hp']
            group_earliest_start = max(group_earliest_start, tug['earliest_start'])
            
            if group_hp >= task_min_hp[t_idx] - EPS:
                if len(current_group) <= task_max_k[t_idx]:
                    # Final feasibility check for all tugs in group (synchronized start)
                    all_feasible = True
                    for k_id in current_group:
                        dest_node = num_tasks + abs(tug_base_map[k_id])
                        ret_time = group_earliest_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"]
                        if ret_time > horizon + EPS:
                            all_feasible = False
                            break
                    
                    if all_feasible:
                        # Scoring Logic
                        # 1. Temporal Urgency: Slack relative to window
                        slack = task_tw_upper[t_idx] - group_earliest_start
                        norm_urgency = 1.0 - (max(0, slack) / horizon)
                        
                        # 2. Resource Scarcity: How many tugs could have done this?
                        scarcity = 1.0 - (len(potential_tugs) / num_tugboats)
                        
                        # 3. Efficiency: Power waste minimization
                        pwr_waste = (group_hp - task_min_hp[t_idx]) / (group_hp + EPS)
                        norm_efficiency = 1.0 - pwr_waste
                        
                        # Composite Score (Balanced for stability)
                        score = (norm_urgency * 0.40) + (scarcity * 0.30) + (norm_efficiency * 0.30)
                        
                        task_candidates.append({
                            'op': AppendTaskOperator(current_group, tid, group_earliest_start),
                            'score': score
                        })
                break
            if len(current_group) >= task_max_k[t_idx]:
                break

    if not task_candidates:
        return None, {}

    # Final selection: highest score
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}