from src.problems.mtrsp_md.components import *
import math

def spatio_temporal_resource_coupling_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Resource Coupling (STRC) Heuristic.
    
    This heuristic prioritizes task-tugboat assignments by evaluating the 'coupling strength'
    between uncompleted tasks and available tugboat resources. It balances 
    base-load distribution, collaborative idle time, and fuel efficiency.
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

    # 3. Calculate Tugboat and Base Status
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_dispatched': len(routes[k]) > 0
        })

    # 4. Evaluate Tasks based on Coupling Strength
    best_op = None
    max_coupling_score = -float('inf')
    
    # Sort tasks by a mix of urgency and required resources
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for first departure
            if not tug['is_dispatched'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Location keys
            travel_key = f"{tug['node']}_{tid}"
            dest_node = num_tasks + abs(tug['b_id'])
            return_key = f"{tid}_{dest_node}"
            
            if travel_key not in time_matrix or return_key not in time_matrix:
                continue
                
            travel_time = time_matrix[travel_key]
            return_time = time_matrix[return_key]
            
            # Timing
            arrival_time = tug['time'] + travel_time
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]:
                continue
            if earliest_start + task_durations[t_idx] + return_time > horizon:
                continue
                
            # Fuel
            fuel_needed = (travel_time * tug_betas[k] * tug['hp']) + \
                          (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                          (return_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + fuel_needed > tug_fuel_cap[k]:
                continue
            
            # Score this specific tugboat for this task
            # Priority: low idle time, low fuel/hp ratio
            idle_time = earliest_start - arrival_time
            efficiency = tug['hp'] / (fuel_needed + 1e-6)
            
            feasible_tugs.append({
                'id': k, 'arr': arrival_time, 'start': earliest_start,
                'hp': tug['hp'], 'efficiency': efficiency, 'idle': idle_time
            })

        if not feasible_tugs:
            continue

        # Coalition Strategy: Balance efficiency and speed
        feasible_tugs.sort(key=lambda x: (x['start'], -x['efficiency']))
        
        selected_tugs = []
        acc_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if acc_hp >= task_hp_req[t_idx]:
                break
        
        if acc_hp < task_hp_req[t_idx]:
            continue
            
        # 5. Global Scoring for the Operator
        actual_start = max(max_arr, task_tw_lower[t_idx])
        
        # S1: Urgency (Exponentially grows as deadline nears)
        urgency = math.exp(3.0 * (1.0 - (task_tw_upper[t_idx] - actual_start) / horizon))
        
        # S2: Resource Scarcity (How many tugs were able to reach this?)
        scarcity = 15.0 / (len(feasible_tugs) + 1.0)
        
        # S3: Fleet Synergetic Idle (Minimize total wait time for the group)
        total_wait = sum(actual_start - t['arr'] for t in selected_tugs)
        wait_penalty = 2.0 * (total_wait / (len(selected_tugs) * horizon + 1e-6))
        
        # S4: Base Preservation (Avoid using the last tugboat of a base unless necessary)
        base_preservation = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                usage_ratio = base_usage[tug_bases[k_id]] / base_caps[b_idx]
                base_preservation += 5.0 * (usage_ratio ** 3)

        coupling_score = urgency + scarcity - wait_penalty - base_preservation
        
        if coupling_score > max_coupling_score:
            max_coupling_score = coupling_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}