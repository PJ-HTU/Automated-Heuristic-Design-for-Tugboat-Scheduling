from src.problems.mtrsp_md.components import *
import math

def robust_regret_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatio-Temporal Regret Heuristic (RSTRH).
    
    Fixes feasibility issues by implementing strict look-ahead checks for fuel, 
    base capacity, and time windows, including the return-to-base leg.
    """
    
    # 1. Extract Problem Data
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

    # 3. Calculate Accurate Tugboat States
    # We need to know: current time, current node, fuel spent so far
    tug_states = []
    base_usage = {} # How many unique tugboats from each base are used
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Initialize base usage tracking
        if home_base not in base_usage:
            base_usage[home_base] = 0
            
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                t_key = f"{prev}_{tid}"
                travel_time = time_matrix.get(t_key, 0.0)
                # Fuel: Travel + Service
                c_fuel += (travel_time * tug_betas[k] * tug_hp[k])
                c_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                # Time: Start time + Duration
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 
            'base': home_base, 'hp': tug_hp[k]
        })

    # 4. Evaluate Tasks
    best_op = None
    best_score = -float('inf')
    
    # Prioritize tasks by urgency (TW lower bound)
    candidates = sorted(uncompleted, key=lambda x: task_tw_lower[x-1])
    # Limit search for efficiency
    candidates = candidates[:min(len(candidates), 30)]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            b_idx = abs(tug['base']) - 1
            
            # Constraint: Base Capacity
            if not routes[k] and base_usage[tug['base']] >= base_caps[b_idx]:
                continue
            
            # Constraint: Travel Connectivity
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Constraint: Latest Start Time
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Constraint: Return to Base (Origin Return)
            dest_node = num_tasks + abs(tug['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            # Calculate full trip feasibility (Current -> Task -> Base)
            start_time = max(arr_time, task_tw_lower[t_idx])
            end_time = start_time + task_durations[t_idx]
            return_arrival = end_time + time_matrix[return_key]
            
            # Constraint: Planning Horizon
            if return_arrival > horizon: continue
            
            # Constraint: Fuel Capacity
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            fuel_to_base = time_matrix[return_key] * tug_betas[k] * tug['hp']
            total_fuel_needed = tug['fuel'] + fuel_to_task + fuel_service + fuel_to_base
            
            if total_fuel_needed > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 'travel': time_matrix[travel_key]
            })
            
        if not feasible_tugs: continue
        
        # Sort by arrival time to find best coalition
        feasible_tugs.sort(key=lambda x: x['arr'])
        
        # Find the best coalition (subset of tugboats) for this task
        best_task_coalition = None
        min_task_cost = float('inf')
        
        for i in range(len(feasible_tugs)):
            group = []
            group_hp = 0.0
            for j in range(i, len(feasible_tugs)):
                group.append(feasible_tugs[j])
                group_hp += feasible_tugs[j]['hp']
                
                if group_hp >= task_hp_req[t_idx]:
                    if len(group) <= task_max_vessels[t_idx]:
                        max_arr = group[-1]['arr']
                        start_t = max(max_arr, task_tw_lower[t_idx])
                        
                        # Cost Metric: Travel time + Idle/Wait time
                        sync_cost = sum(start_t - pt['arr'] for pt in group)
                        travel_cost = sum(pt['travel'] for pt in group)
                        total_c = travel_cost + sync_cost
                        
                        if total_c < min_task_cost:
                            min_task_cost = total_c
                            best_task_coalition = (group, start_t)
                    break
        
        if not best_task_coalition: continue
        
        # 5. Regret-based Scoring
        coalition, start_time = best_task_coalition
        
        # Regret: How many other tugboats could have done this?
        regret = 1.0 / (len(feasible_tugs) + 0.1)
        # Urgency: Proximity to deadline
        urgency = (horizon - (task_tw_upper[t_idx] - start_time)) / horizon
        # HP Efficiency: Don't waste large tugs on small tasks
        hp_efficiency = task_hp_req[t_idx] / (sum(t['hp'] for t in coalition) + 1e-6)
        
        score = (regret * 15.0) + (urgency * 10.0) + (hp_efficiency * 5.0) - (min_task_cost / 10.0)
        
        if score > best_score:
            best_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in coalition],
                task_id=tid,
                start_time=start_time
            )

    return best_op, {}