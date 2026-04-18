from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_sync_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Synchronized Heuristic (RBS).
    
    Fixes feasibility issues by implementing a multi-tugboat synchronization 
    verification step, ensuring that the 'max(arrival_times)' start time 
    does not push any tugboat beyond its fuel capacity or the planning horizon.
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

    # 3. Calculate Current Tugboat States
    # We must accurately track fuel and time after all previous tasks in the route
    tug_states = []
    base_usage = {} # Use dict to handle negative base indices correctly
    for b_idx in range(1, len(base_caps) + 1):
        base_usage[-b_idx] = 0

    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Serve task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort for urgency
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    
    for tid in uncompleted[:30]: # Limit search breadth for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: Only if tug is starting its first task
            # base_caps is 0-indexed, bases are -1, -2...
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest possible start for THIS tug
            early_start = max(arr_time, task_tw_lower[t_idx])
            
            # Basic check: can this tug alone reach the task before TW upper?
            if early_start > task_tw_upper[t_idx]: continue
            
            # Check if a return path exists at all
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'b_id': tug['b_id'], 'is_new': not tug['in_use'],
                'current_fuel': tug['fuel'], 'ret_time': time_matrix[ret_key]
            })

        if not feasible_tugs: continue

        # Sort tugs by efficiency (travel time and horsepower contribution)
        feasible_tugs.sort(key=lambda x: (x['travel_time'], -x['hp']))
        
        selected_tugs = []
        temp_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            temp_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if temp_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        # VALIDATION: Check requirements and Synchronized Feasibility
        if temp_hp < task_hp_req[t_idx]: continue
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        if sync_start > task_tw_upper[t_idx]: continue
        
        # CRITICAL FEASIBILITY CHECK: Re-verify every selected tug with the sync_start
        all_sync_feasible = True
        for st in selected_tugs:
            k_id = st['id']
            finish_t = sync_start + task_durations[t_idx]
            # Time check including return
            if finish_t + st['ret_time'] > horizon:
                all_sync_feasible = False; break
            
            # Fuel check including return
            service_fuel = task_durations[t_idx] * tug_alphas[k_id] * tug_hp[k_id]
            travel_to_fuel = st['travel_time'] * tug_betas[k_id] * tug_hp[k_id]
            return_fuel = st['ret_time'] * tug_betas[k_id] * tug_hp[k_id]
            
            if st['current_fuel'] + travel_to_fuel + service_fuel + return_fuel > tug_fuel_cap[k_id]:
                all_sync_feasible = False; break
        
        if not all_sync_feasible: continue

        # 5. Scoring Logic (Prioritize Resource Scarcity and Urgency)
        urgency = 1.0 - ((task_tw_upper[t_idx] - sync_start) / horizon)
        efficiency = - (sum(t['travel_time'] for t in selected_tugs) / (len(selected_tugs) * horizon))
        
        # Resource Scarcity: How many tugs could have done this?
        scarcity = 1.0 / (len(feasible_tugs) + 1)
        
        score = (5.0 * urgency) + (2.0 * efficiency) + (3.0 * scarcity)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}