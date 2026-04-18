from src.problems.mtrsp_md.components import *
import math

def bottleneck_coalition_fixed_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Standardized Resource-Bottleneck-Aware Coalition (RBAC) - Fixed for Feasibility.
    Ensures all constraints (Fuel, Time, Base Capacity, HP) are met before proposing an operator.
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

    # 3. Assess Tugboat States and Base Usage
    tug_states = []
    # Base usage: a tugboat uses a base slot if it has any tasks in its route
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task
                move_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(move_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                
                # Service
                s_time = task_start_times[tid]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = s_time + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
        
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel_used': curr_fuel, 'b_id': b_id, 'hp': tug_hp[k],
            'active': len(routes[k]) > 0
        })

    # 4. Filter and Prioritize Tasks (Bottleneck logic)
    # Sort by Earliest Deadline First (EDF) and HP requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))

    best_op = None
    max_priority_score = -1.0

    # 5. Evaluate Tasks
    for tid in uncompleted[:12]: # Limit search for efficiency
        t_idx = tid - 1
        req_hp = task_hp_req[t_idx]
        
        # Determine feasible tugboats for this task
        candidate_tugs = []
        for state in tug_states:
            k = state['id']
            b_idx = abs(state['b_id']) - 1 # Base index for base_caps
            
            # C7/C8: Base Capacity Check (if tug is starting fresh)
            if not state['active'] and base_usage[state['b_id']] >= base_caps[b_idx]:
                continue
            
            # C12/C13: Time Propagation
            move_key = f"{state['node']}_{tid}"
            if move_key not in time_matrix: continue
            
            travel_to_task = time_matrix[move_key]
            earliest_arr = state['time'] + travel_to_task
            start_possible = max(earliest_arr, task_tw_lower[t_idx])
            
            if start_possible > task_tw_upper[t_idx]:
                continue
            
            # C11/C4: Return to Base Check (Must be able to go Task -> Home Base)
            dest_node = num_tasks + abs(state['b_id'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            travel_home = time_matrix[return_key]
            finish_time = start_possible + task_durations[t_idx]
            if finish_time + travel_home > horizon:
                continue
                
            # C14: Fuel Check (Current + Move + Service + Return)
            fuel_move = travel_to_task * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = travel_home * tug_betas[k] * tug_hp[k]
            
            total_fuel_needed = state['fuel_used'] + fuel_move + fuel_service + fuel_return
            if total_fuel_needed > tug_fuel_cap[k]:
                continue
            
            # If all checks pass, tug is a candidate
            candidate_tugs.append({
                'id': k,
                'arrival': earliest_arr,
                'hp': state['hp'],
                'marginal_fuel': fuel_move + fuel_service,
                'active': state['active']
            })

        if not candidate_tugs:
            continue
            
        # Greedy Coalition Building: Pick best tugs until HP requirement met
        # Prefer active tugs (no new base capacity used) and lower fuel consumption
        candidate_tugs.sort(key=lambda x: (not x['active'], x['marginal_fuel']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for ct in candidate_tugs:
            selected_tugs.append(ct)
            current_hp += ct['hp']
            latest_arrival = max(latest_arrival, ct['arrival'])
            
            if current_hp >= req_hp:
                break
        
        # Validate Coalition Feasibility
        if current_hp >= req_hp and len(selected_tugs) <= task_max_vessels[t_idx]:
            final_start = max(latest_arrival, task_tw_lower[t_idx])
            
            # Double check window again for the coalition start time
            if final_start <= task_tw_upper[t_idx]:
                # Scoring: Priority to high HP, urgent tasks with low fuel cost
                urgency = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
                hp_val = req_hp / 1000.0
                fuel_cost = sum(t['marginal_fuel'] for t in selected_tugs) / 1000.0
                
                score = (urgency * 5.0) + (hp_val * 2.0) - fuel_cost
                
                if score > max_priority_score:
                    max_priority_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=[t['id'] for t in selected_tugs],
                        task_id=tid,
                        start_time=final_start
                    )

    return best_op, {}