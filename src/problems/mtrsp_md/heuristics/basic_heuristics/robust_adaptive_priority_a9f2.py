from src.problems.mtrsp_md.components import *
import math

def robust_adaptive_priority_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Adaptive Priority Heuristic (RAPH).
    
    Improves stability by:
    1. Local normalization of scores based on the current set of available tasks.
    2. Minimizing 'Horsepower Waste' to preserve high-capacity resources.
    3. Incorporating tugboat idle time and fuel efficiency into the selection.
    4. Balancing base utilization to prevent early spatial bottlenecks.
    """
    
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

    # 1. Base and Tugboat State Tracking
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

    # 2. Identify Candidates
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    task_options = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            # Base capacity check for new departures
            if not state['is_active']:
                b_idx = abs(state['base']) - 1
                if base_usage[state['base']] >= base_caps[b_idx]:
                    continue
            
            # Reachability and Time Window
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            arr_time = state['time'] + t_travel
            if arr_time > task_tw_upper[t_idx] + EPS: continue
            
            # Return to base check
            dest_node = num_tasks + abs(state['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            actual_start = max(arr_time, task_tw_lower[t_idx])
            t_return = time_matrix[return_key]
            finish_time = actual_start + task_durations[t_idx]
            
            if finish_time + t_return > horizon + EPS: continue
            
            # Fuel check
            fuel_needed = (t_travel * tug_beta[k] * tug_hp[k] +
                           task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                           t_return * tug_beta[k] * tug_hp[k])
            if state['fuel_consumed'] + fuel_needed > tug_fuel_cap[k] + EPS: continue
            
            feasible_tugs.append({
                'id': k,
                'earliest_start': actual_start,
                'hp': tug_hp[k],
                'idle_time': actual_start - state['time'],
                'fuel_cost': fuel_needed
            })
            
        if not feasible_tugs:
            continue

        # Sort tugboats to minimize HP waste and start time
        # We want tugboats that can start early, but also prioritize smaller ones if they fit
        feasible_tugs.sort(key=lambda x: (x['earliest_start'], x['hp']))
        
        assigned_tugs = []
        current_hp = 0.0
        max_start = 0.0
        
        for tug in feasible_tugs:
            assigned_tugs.append(tug)
            current_hp += tug['hp']
            max_start = max(max_start, tug['earliest_start'])
            if current_hp >= task_min_hp[t_idx] - EPS:
                break
        
        if current_hp >= task_min_hp[t_idx] - EPS and len(assigned_tugs) <= task_max_k[t_idx]:
            # Verify all can still return if delayed to max_start
            all_can_return = True
            total_fuel_group = 0.0
            for tug_data in assigned_tugs:
                k_id = tug_data['id']
                dest_node = num_tasks + abs(tug_base_map[k_id])
                if max_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon + EPS:
                    all_can_return = False
                    break
                total_fuel_group += tug_data['fuel_cost']
            
            if all_can_return:
                task_options.append({
                    'tid': tid,
                    'tugs': [t['id'] for t in assigned_tugs],
                    'start_time': max_start,
                    'hp_waste': current_hp - task_min_hp[t_idx],
                    'tw_urgency': task_tw_upper[t_idx] - max_start,
                    'reachability': len(feasible_tugs),
                    'total_fuel': total_fuel_group
                })

    if not task_options:
        return None, {}

    # 3. Local Normalization Scoring
    # Determine ranges for normalization to handle instance variance
    min_urgency = min(o['tw_urgency'] for o in task_options)
    max_urgency = max(o['tw_urgency'] for o in task_options) + EPS
    min_reach = min(o['reachability'] for o in task_options)
    max_reach = max(o['reachability'] for o in task_options) + EPS
    
    scored_candidates = []
    for opt in task_options:
        # Urgency: 1.0 if at latest possible start, 0.0 if plenty of time
        s_urgency = 1.0 - ((opt['tw_urgency'] - min_urgency) / (max_urgency - min_urgency))
        
        # Scarcity: 1.0 if few tugboats can do it, 0.0 if many can
        s_scarcity = 1.0 - ((opt['reachability'] - min_reach) / (max_reach - min_reach))
        
        # Efficiency: Prefer less HP waste and less fuel
        s_efficiency = 1.0 / (1.0 + opt['hp_waste'] / 1000.0 + opt['total_fuel'] / 5000.0)
        
        # Weighted Score
        score = (s_urgency * 0.50) + (s_scarcity * 0.30) + (s_efficiency * 0.20)
        scored_candidates.append((score, opt))

    # 4. Final selection
    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    best_opt = scored_candidates[0][1]
    
    operator = AppendTaskOperator(
        tugboat_ids=best_opt['tugs'],
        task_id=best_opt['tid'],
        start_time=best_opt['start_time']
    )
    
    return operator, {}