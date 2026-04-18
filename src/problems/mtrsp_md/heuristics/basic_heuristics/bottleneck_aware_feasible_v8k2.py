from src.problems.mtrsp_md.components import *
import math

def bottleneck_aware_feasible_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Bottleneck-Aware Feasible Heuristic (BAF).
    
    Fixes feasibility issues by implementing rigorous look-ahead checks for:
    1. Exact fuel consumption including the mandatory return-to-base leg.
    2. Precise base departure capacity tracking.
    3. Correct node encoding for multi-base destination nodes.
    4. Synchronized arrival times for collaborative tasks.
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
    base_caps = problem_state['base_capacity'] # list where index i is capacity for base -(i+1)
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Accurately Calculate Current Tugboat States
    tug_states = []
    # base_id is negative (-1, -2, ...). Mapping to 0-indexed capacity list: abs(id)-1
    base_usage = {-(i+1): 0 for i in range(len(base_caps))}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Initial state: at home base
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Time is fixed by the solution's start time for that task
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel_used': c_fuel,
            'home_base': home_base, 'hp': tug_hp[k]
        })

    # 4. Evaluation Loop
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by a mix of urgency (TW upper) and demand (HP)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted[:25]: # Search window for efficiency
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            home_base = state['home_base']
            
            # Constraint: Base Departure Capacity
            if not routes[k]:
                if base_usage[home_base] >= base_caps[abs(home_base)-1]:
                    continue
            
            # Constraint: Reachability (Previous Node to Task)
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix:
                continue
            
            travel_time = time_matrix[travel_key]
            earliest_arr = state['time'] + travel_time
            # Check if we can ever make the time window
            if earliest_arr > task_tw_upper[t_idx]:
                continue
            
            # Constraint: Return to Base (Task to Home Base Destination)
            # Node Encoding: Base -b has destination n + b
            dest_node = num_tasks + abs(home_base)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix:
                continue
            
            return_time = time_matrix[return_key]
            
            # Check if return is possible within horizon
            # Latest possible start is task_tw_upper
            service_finish = max(earliest_arr, task_tw_lower[t_idx]) + task_durations[t_idx]
            if service_finish + return_time > horizon:
                continue

            # Constraint: Fuel Capacity (Crucial Fix: Calculate total including new return leg)
            # Total = (Already used) + (Travel to task) + (Service) + (Travel to base)
            fuel_to_task = travel_time * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_to_base = return_time * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = state['fuel_used'] + fuel_to_task + fuel_service + fuel_to_base
            if total_projected_fuel > tug_fuel_cap[k]:
                continue
                
            feasible_tugs_for_task.append({
                'id': k, 
                'hp': tug_hp[k], 
                'arr': earliest_arr,
                'cost': (fuel_to_task + fuel_service),
                'travel_dist': travel_time
            })

        if not feasible_tugs_for_task:
            continue

        # 5. Collaborative Coalition Building
        # Sort by arrival time then fuel efficiency
        feasible_tugs_for_task.sort(key=lambda x: (x['arr'], x['cost']))
        
        selected_ids = []
        current_hp = 0.0
        max_arr_time = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_ids.append(ft['id'])
            current_hp += ft['hp']
            max_arr_time = max(max_arr_time, ft['arr'])
            
            if current_hp >= task_hp_req[t_idx]:
                break
            if len(selected_ids) >= task_max_vessels[t_idx]:
                break
        
        # Verify if requirements met
        if current_hp < task_hp_req[t_idx]:
            continue
            
        final_start_time = max(max_arr_time, task_tw_lower[t_idx])
        if final_start_time > task_tw_upper[t_idx]:
            continue

        # 6. Scoring (Bottleneck + Efficiency)
        # Resource Slack Index (RSI) proxy
        rsi_proxy = sum(t['hp'] for t in feasible_tugs_for_task) / (task_hp_req[t_idx] + 1)
        
        # High score for tight windows and low resource availability
        urgency = 1.0 / (task_tw_upper[t_idx] - final_start_time + 0.1)
        bottleneck = 1.0 / (rsi_proxy + 0.1)
        
        # Penalize long travel times
        efficiency = - (max_arr_time / horizon)
        
        score = (bottleneck * 50.0) + (urgency * 20.0) + (efficiency * 10.0)

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=selected_ids,
                task_id=tid,
                start_time=final_start_time
            )

    return best_op, {}