from src.problems.mtrsp_md.components import *
import math

def enhanced_bottleneck_balancing_a7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Enhanced Bottleneck-Urgency Balancing (EBUB) Heuristic.
    
    This heuristic improves stability by using normalized scoring metrics and 
    a more robust resource scarcity index that accounts for tugboat-to-task 
    compatibility. It minimizes performance variance by adaptively balancing 
    spatial efficiency, temporal urgency, and resource availability.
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

    # 3. Pre-calculate Tugboat States and Base Usage
    tug_states = []
    # Map base ID (e.g., -1) to current count of dispatched tugboats
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service fuel
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Task Compatibility & Scarcity Analysis
    # Count how many tugboats can physically reach each task within its window
    task_compatibility = {}
    for tid in uncompleted:
        count = 0
        t_idx = tid - 1
        for tug in tug_states:
            travel_key = f"{tug['node']}_{tid}"
            if travel_key in time_matrix:
                arr_time = tug['time'] + time_matrix[travel_key]
                if arr_time <= task_tw_upper[t_idx]:
                    count += 1
        task_compatibility[tid] = count

    # 5. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort by urgency and rarity to focus search
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_compatibility[x]))
    search_limit = min(len(uncompleted), 15)
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: if tugboat is at base, can it leave?
            if not tug['in_use']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # 1. Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # 2. Return path feasibility (Mandatory for Origin Return)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # 3. Fuel capacity check
            # Total fuel = current + travel to task + service + travel to base
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_travel_to = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            f_return = ret_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_travel_to + f_service + f_return > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'id': k, 
                'hp': tug['hp'], 
                'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'idle_time': start_time - tug['time'],
                'fuel_cost': f_travel_to + f_service,
                'b_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # Collaborative Coalition Building
        # Prioritize efficiency: low travel time and low idle time
        feasible_tugs.sort(key=lambda x: (x['travel_time'] + 0.5 * x['idle_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Final timing
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Logic (Normalized for Stability)
        # A. Resource Scarcity (Rarity of tugboats for this task)
        scarcity_score = 10.0 / (task_compatibility[tid] + 1)
        
        # B. Temporal Urgency
        # Higher score for tasks closer to their deadline
        time_rem = task_tw_upper[t_idx] - sync_start
        urgency_score = 5.0 * (1.0 - (time_rem / horizon))
        
        # C. Spatial Efficiency
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = 3.0 * (1.0 - (avg_travel / (horizon / 2)))
        
        # D. Base Load Balancing
        # Penalize using a tugboat from a base that is nearing its capacity
        base_penalty = 0.0
        for st in selected_tugs:
            if not tug_states[st['id']]['in_use']:
                b_idx = abs(st['b_id']) - 1
                usage_ratio = base_usage[st['b_id']] / base_caps[b_idx]
                base_penalty += 2.0 * usage_ratio

        total_score = scarcity_score + urgency_score + efficiency_score - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}