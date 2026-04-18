from src.problems.mtrsp_md.components import *
import math

def robust_feasible_scheduler_q2r9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Feasible Scheduler (RFS).
    
    Fixes feasibility by:
    1. Implementing cumulative fuel consumption tracking.
    2. Strict base capacity management.
    3. Look-ahead return-to-base validation for time and fuel.
    4. Synchronized start times for collaborative tasks.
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

    # 3. Precise Tugboat State Tracking (Cumulative)
    tug_states = []
    # Base indices are -1, -2, ... Map them to 0, 1, ... for base_caps access
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base_idx = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base_idx)
        
        if routes[k]:
            base_usage[home_base_idx] += 1
            prev = str(home_base_idx)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base_idx, 'hp': tug_hp[k], 'active': len(routes[k]) > 0
        })

    # 4. Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Priority: Earlier deadlines first
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_tw_lower[x-1]))
    
    for tid in uncompleted[:30]: # Limit search breadth for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity check (only for first dispatch)
            if not tug['active']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # C12/C13: Reachability and Time Window
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Must start before window closes
            if arr_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # Potential start time for this specific tugboat
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            # C11: Planning Horizon and Return Path Safety
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if earliest_start + task_durations[t_idx] + ret_time > horizon + 1e-6: continue
            
            # C14: Fuel Constraint (Cumulative)
            # Fuel = Current + Travel to Task + Service + Return to Base (Safety check)
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = ret_time * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = tug['fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_projected_fuel > tug_fuel_cap[k] + 1e-6: continue
            
            feasible_tugs.append({
                'id': k, 
                'hp': tug['hp'], 
                'arr': arr_time,
                'fuel_inc_no_ret': fuel_to_task + fuel_service
            })

        if not feasible_tugs: continue

        # Check if we can meet C2 (Horsepower) and C1 (Max Tugs)
        feasible_tugs.sort(key=lambda x: x['arr']) # Prioritize earlier arrivals
        
        selected_tugs = []
        current_hp = 0.0
        max_arr_for_coalition = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr_for_coalition = max(max_arr_for_coalition, ft['arr'])
            
            if current_hp >= task_hp_req[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        # Final feasibility gate for the coalition
        if current_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue

        # Synchronized Start Time (must be feasible for ALL selected tugs)
        sync_start = max(max_arr_for_coalition, task_tw_lower[t_idx])
        if sync_start > task_tw_upper[t_idx] + 1e-6:
            continue
            
        # Double check return path for all selected with the sync_start
        coalition_valid = True
        for st in selected_tugs:
            dest_node = num_tasks + abs(tug_bases[st['id']])
            if sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon + 1e-6:
                coalition_valid = False
                break
        if not coalition_valid: continue

        # Scoring logic (Strategy: Resource Scarcity)
        rsi = sum(t['hp'] for t in feasible_tugs) / (task_hp_req[t_idx] + 1.0)
        urgency = (horizon - task_tw_upper[t_idx]) / horizon
        
        # Reward high urgency and low resource availability
        score = (1.0 / (rsi + 0.5)) * 50.0 + urgency * 30.0
        # Penalty for starting late
        score -= (sync_start / horizon) * 10.0
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}