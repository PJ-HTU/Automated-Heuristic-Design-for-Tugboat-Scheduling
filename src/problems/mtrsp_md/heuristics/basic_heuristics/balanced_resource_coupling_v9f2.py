from src.problems.mtrsp_md.components import *
import math

def balanced_resource_coupling_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource Coupling (BRC) Heuristic.
    Fixes feasibility issues by implementing strict look-ahead for fuel and time 
    including the mandatory return-to-base leg.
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
    
    EPS = 1e-7

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Accurate Tugboat States (Current Node, Time, and Fuel consumed so far)
    tug_states = []
    # Count how many tugboats are already dispatched from each base
    base_dispatched_count = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            base_dispatched_count[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += (t_travel * tug_betas[k] * tug_hp[k])
                # Service
                curr_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    best_op = None
    max_coupling_score = -float('inf')

    # 4. Evaluate Candidates
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # Constraint C7/C8: Base capacity (only if starting a new route)
            if not routes[k]:
                if base_dispatched_count[b_id] >= base_caps[abs(b_id)-1]:
                    continue
            
            # Time & Fuel Check
            edge_key = f"{tug['node']}_{tid}"
            if edge_key not in time_matrix: continue
            
            travel_to_time = time_matrix[edge_key]
            arrival_time = tug['time'] + travel_to_time
            early_start = max(arrival_time, task_tw_lower[t_idx])
            
            # Constraint C10: Latest start time
            if early_start > task_tw_upper[t_idx] + EPS: continue
            
            # Constraint C11 & C12: Return trip feasibility
            # Must be able to finish task AND return to home base within horizon and fuel
            dest_node = num_tasks + abs(b_id)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            finish_time = early_start + task_durations[t_idx]
            
            if finish_time + return_travel_time > horizon + EPS: continue
            
            # Fuel check: current + travel_to + service + travel_back
            fuel_to = travel_to_time * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_back = return_travel_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + fuel_to + fuel_service + fuel_back > tug['fuel_cap'] + EPS:
                continue
                
            feasible_tugs_for_task.append({
                'id': k,
                'arrival': arrival_time,
                'hp': tug['hp'],
                'marginal_fuel': fuel_to + fuel_service,
                'is_active': 1 if routes[k] else 0
            })

        if not feasible_tugs_for_task: continue

        # Greedy Coalition Building
        # Prioritize active tugs to minimize new dispatches, then by arrival time
        feasible_tugs_for_task.sort(key=lambda x: (-x['is_active'], x['arrival']))
        
        selected_tugs = []
        needed_hp = task_hp_req[t_idx]
        current_hp = 0.0
        max_required_arrival = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_required_arrival = max(max_required_arrival, ft['arrival'])
            if current_hp >= needed_hp - EPS:
                break
        
        # Verify coalition feasibility
        if current_hp < needed_hp - EPS or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        final_start_time = max(max_required_arrival, task_tw_lower[t_idx])
        if final_start_time > task_tw_upper[t_idx] + EPS:
            continue

        # 5. Scoring Logic (Spatio-Temporal coupling)
        # Urgency: tasks with earlier upper windows
        urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
        # Scarcity: tasks that fewer tugboats can reach
        scarcity = 1.0 / (len(feasible_tugs_for_task) + 0.1)
        # Efficiency: minimize idle time/waiting
        wait_time = final_start_time - max_required_arrival
        efficiency = 1.0 / (wait_time + 1.0)
        
        score = (urgency * 20.0) + (scarcity * 15.0) + (efficiency * 10.0)
        
        if score > max_coupling_score:
            max_coupling_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=final_start_time
            )

    return best_op, {}