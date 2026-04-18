from src.problems.mtrsp_md.components import *
import math

def dynamic_bottleneck_aware_f8w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Bottleneck-Aware Heuristic (DBAH).
    
    This heuristic prioritizes tasks based on 'Resource Scarcity' and 'Temporal Pressure',
    while selecting tugboat coalitions that minimize the 'Opportunity Cost' of 
    using highly flexible vessels.
    """
    
    # 1. Data Extraction
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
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
    
    EPS = 1e-5

    # 2. Track Tugboat States and Base Usage
    base_usage = {}
    for b_id in range(1, problem_state['num_bases'] + 1):
        base_usage[-b_id] = 0
        
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in sol.routes[k]:
                # Travel to task
                t_travel = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                curr_fuel += t_travel * tug_beta[k] * tug_hp[k]
                # Service
                start_t = sol.task_start_times[tid]
                duration = task_durations[tid-1]
                curr_fuel += duration * tug_alpha[k] * tug_hp[k]
                curr_time = start_t + duration
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k,
            'node': curr_node,
            'time': curr_time,
            'fuel': curr_fuel,
            'hp': tug_hp[k],
            'base': home_base,
            'active': len(sol.routes[k]) > 0
        })

    # 3. Analyze Task Scarcity and Feasibility
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    task_accessibility = {} # How many tugs can reach task T
    task_feasible_tugs = {} # List of (tug_id, arrival_time, marginal_fuel)
    
    for tid in uncompleted:
        t_idx = tid - 1
        task_feasible_tugs[tid] = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            # Base capacity check
            if not state['active']:
                b_idx = abs(state['base']) - 1
                if base_usage[state['base']] >= base_caps[b_idx]:
                    continue
            
            # Reachability
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[travel_key]
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx] + EPS: continue
            
            # Return path check
            dest_node = num_tasks + abs(state['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            finish_time = earliest_start + task_durations[t_idx]
            total_time = finish_time + time_matrix[return_key]
            if total_time > horizon + EPS: continue
            
            # Fuel check
            fuel_req = (time_matrix[travel_key] * tug_beta[k] * tug_hp[k] + 
                        task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                        time_matrix[return_key] * tug_beta[k] * tug_hp[k])
            
            if state['fuel'] + fuel_req > tug_fuel_cap[k] + EPS: continue
            
            task_feasible_tugs[tid].append({
                'id': k,
                'arrival': arr_time,
                'fuel_cost': fuel_req,
                'hp': tug_hp[k]
            })
            
        task_accessibility[tid] = len(task_feasible_tugs[tid])

    # 4. Score and Select the Best Move
    best_op = None
    max_priority = -1.0

    # Sort tasks by scarcity (fewer tugs available) and urgency
    uncompleted.sort(key=lambda x: (task_accessibility[x], task_tw_upper[x-1]))

    for tid in uncompleted[:10]: # Look at top 10 most "constrained" tasks
        if task_accessibility[tid] == 0: continue
        
        t_idx = tid - 1
        # Sort available tugs by arrival time then by HP efficiency
        available = sorted(task_feasible_tugs[tid], key=lambda x: (x['arrival'], x['fuel_cost']))
        
        # Greedy Coalition Formation with Bottleneck Awareness
        chosen_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug_info in available:
            chosen_tugs.append(tug_info['id'])
            current_hp += tug_info['hp']
            latest_arrival = max(latest_arrival, tug_info['arrival'])
            
            if current_hp >= task_min_hp[t_idx] - EPS:
                if len(chosen_tugs) <= task_max_k[t_idx]:
                    # Validate coalition return feasibility (since start time might have shifted)
                    start_time = max(latest_arrival, task_tw_lower[t_idx])
                    valid_coalition = True
                    total_fuel_impact = 0.0
                    
                    for kid in chosen_tugs:
                        dest = num_tasks + abs(tug_base_map[kid])
                        if start_time + task_durations[t_idx] + time_matrix[f"{tid}_{dest}"] > horizon + EPS:
                            valid_coalition = False
                            break
                        # Fuel is already roughly checked, but we sum the marginal impact
                        # Marginal cost = (Travel to + Service)
                        t_key = f"{tug_states[kid]['node']}_{tid}"
                        total_fuel_impact += (time_matrix[t_key] * tug_beta[kid] * tug_hp[kid] + 
                                              task_durations[t_idx] * tug_alpha[kid] * tug_hp[kid])
                    
                    if valid_coalition:
                        # Scoring: 
                        # Higher scarcity (lower accessibility) -> higher priority
                        # Earlier deadline -> higher priority
                        # Lower fuel impact -> higher priority
                        
                        scarcity_factor = 1.0 / (task_accessibility[tid] + 1)
                        urgency_factor = (horizon - task_tw_upper[t_idx]) / horizon
                        efficiency_factor = 1.0 / (1.0 + (total_fuel_impact / 5000.0))
                        
                        priority = (scarcity_factor * 0.5) + (urgency_factor * 0.3) + (efficiency_factor * 0.2)
                        
                        if priority > max_priority:
                            max_priority = priority
                            best_op = AppendTaskOperator(chosen_tugs, tid, start_time)
                break
            if len(chosen_tugs) >= task_max_k[t_idx]:
                break

    return best_op, {}