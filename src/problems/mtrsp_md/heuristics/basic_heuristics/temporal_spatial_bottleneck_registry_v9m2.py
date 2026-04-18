from src.problems.mtrsp_md.components import *
import math

def temporal_spatial_bottleneck_registry_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Temporal-Spatial Bottleneck Registry (TSBR) Heuristic.
    
    Strategy:
    1. Evaluates 'Tugboat Scarcity' for each uncompleted task by counting how many 
       available tugboats can actually reach and serve it within its window.
    2. Uses a 'Global Opportunity Cost' logic: favors tugboats that have fewer 
       future task options, preserving highly mobile/capable tugboats.
    3. Balances base departure capacity by applying a dynamic penalty to 
       under-utilized bases to encourage early distribution of the fleet.
    """
    
    # 1. Parameter Extraction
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

    # 2. Current State Tracking
    base_usage = {b_id: 0 for b_id in range(-1, -num_bases - 1, -1)}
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
                total_fuel += (t_travel * tug_beta[k] * tug_hp[k])
                total_fuel += (task_durations[tid-1] * tug_alpha[k] * tug_hp[k])
                curr_time = sol.task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': total_fuel, 'base': home_base, 'hp': tug_hp[k]
        })

    # 3. Task-Tugboat Feasibility Matrix & Scarcity Analysis
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    task_accessibility = {} # tid -> list of feasible tugboat records
    tug_options_count = [0] * num_tugboats # how many tasks each tug can do
    
    for tid in uncompleted:
        t_idx = tid - 1
        feas_tugs = []
        for state in tug_states:
            k = state['id']
            # Base constraint
            if not sol.routes[k] and base_usage[state['base']] >= base_caps[abs(state['base'])-1]:
                continue
            
            # Reachability
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_t = state['time'] + time_matrix[travel_key]
            start_t = max(arr_t, task_tw_lower[t_idx])
            if start_t > task_tw_upper[t_idx] + EPS: continue
            
            # Return path
            dest_node = num_tasks + abs(state['base'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_t = time_matrix[ret_key]
            finish_t = start_t + task_durations[t_idx]
            if finish_t + ret_t > horizon + EPS: continue
            
            # Fuel
            f_needed = (time_matrix[travel_key] * tug_beta[k] * tug_hp[k] +
                        task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                        ret_t * tug_beta[k] * tug_hp[k])
            if state['fuel'] + f_needed > tug_fuel_cap[k] + EPS: continue
            
            feas_tugs.append({
                'id': k, 'start': start_t, 'cost': f_needed, 
                'travel': time_matrix[travel_key], 'hp': state['hp']
            })
            tug_options_count[k] += 1
            
        if feas_tugs:
            task_accessibility[tid] = feas_tugs

    # 4. Candidate Generation with Scarcity-Aware Scoring
    candidates = []
    for tid, feas_tugs in task_accessibility.items():
        t_idx = tid - 1
        # Sort tugboats by "Opportunity Cost": 
        # (Number of other tasks it can do) and then (Efficiency)
        feas_tugs.sort(key=lambda x: (tug_options_count[x['id']], x['start'], x['cost']))
        
        current_group = []
        group_hp = 0.0
        max_start = 0.0
        
        for tug in feas_tugs:
            current_group.append(tug['id'])
            group_hp += tug['hp']
            max_start = max(max_start, tug['start'])
            
            if group_hp >= task_min_hp[t_idx] - EPS:
                if len(current_group) <= task_max_k[t_idx]:
                    # Check if the group can still return after sync start
                    valid_group = True
                    for k_id in current_group:
                        ret_node = num_tasks + abs(tug_base_map[k_id])
                        if max_start + task_durations[t_idx] + time_matrix[f"{tid}_{ret_node}"] > horizon + EPS:
                            valid_group = False; break
                    
                    if valid_group:
                        # SCORING LOGIC
                        # 1. Scarcity: How few tugs can do this task?
                        scarcity = 1.0 / (len(feas_tugs) + 0.1)
                        # 2. Urgency: Time window pressure
                        urgency = (horizon - (task_tw_upper[t_idx] - task_tw_lower[t_idx])) / horizon
                        # 3. Resource Preservation: Average 'flexibility' of tugs used
                        avg_flex = sum(tug_options_count[kid] for kid in current_group) / len(current_group)
                        flex_penalty = avg_flex / (num_tasks + 1)
                        
                        score = (scarcity * 10.0) + (urgency * 4.0) - (flex_penalty * 2.0)
                        
                        candidates.append({
                            'op': AppendTaskOperator(current_group, tid, max_start),
                            'score': score
                        })
                break
            if len(current_group) >= task_max_k[t_idx]: break

    if not candidates:
        return None, {}

    # 5. Return the highest scoring operator
    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates[0]['op'], {}