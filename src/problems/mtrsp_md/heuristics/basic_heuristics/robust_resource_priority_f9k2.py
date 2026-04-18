from src.problems.mtrsp_md.components import *
import math

def robust_resource_priority_f9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Priority (RRP) Heuristic.
    
    Fixes feasibility by implementing a strict look-ahead on fuel, base capacity, 
    and temporal constraints before task assignment.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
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

    # 3. Calculate Accurate Tugboat States and Base Usage
    tug_states = []
    # base_usage track how many tugboats are currently dispatched from each base
    base_usage = {b_id: 0 for b_id in range(-1, -num_bases - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                
                # Perform task (start time is fixed in the current solution)
                s_time = task_start_times[tid]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = s_time + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_dispatched': bool(routes[k])
        })

    # 4. Evaluation with Strict Constraint Checking
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (upper bound) and then by resource intensity
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted[:20]: # Check top 20 candidates for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base departure capacity limit
            # Only check if the tugboat is starting its first journey
            if not tug['is_dispatched']:
                base_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[base_idx]:
                    continue
            
            # C12/C13: Time propagation
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # C10: Time Window
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # C11: Planning Horizon & C4: Return to Home Base
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_travel_time = time_matrix[ret_key]
            finish_time = start_time + task_durations[t_idx]
            if finish_time + ret_travel_time > horizon: continue
            
            # C14: Fuel Capacity (Cumulative)
            # Fuel = (Existing consumed) + (Travel to new task) + (Service) + (New Return to Base)
            f_to_task = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_to_base = ret_travel_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_to_task + f_service + f_to_base > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'is_new': not tug['is_dispatched']
            })

        if not feasible_tugs: continue

        # Check C2: Horsepower requirement
        feasible_tugs.sort(key=lambda x: (x['is_new'], x['travel_time'], -x['hp']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        max_ready_time = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            accumulated_hp += ft['hp']
            max_ready_time = max(max_ready_time, ft['arr'])
            if accumulated_hp >= task_hp_req[t_idx]: break
            
        if accumulated_hp < task_hp_req[t_idx]: continue
        
        # Scoring Logic (Strategic)
        actual_start = max(max_ready_time, task_tw_lower[t_idx])
        urgency = 1.0 - (task_tw_upper[t_idx] - actual_start) / horizon
        efficiency = sum(t['travel_time'] for t in selected_tugs) / (len(selected_tugs) * horizon)
        
        # Penalty for using new tugboats when others are available
        new_vessel_penalty = sum(1 for t in selected_tugs if t['is_new']) * 0.5
        
        score = (urgency * 10.0) - (efficiency * 5.0) - new_vessel_penalty

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}