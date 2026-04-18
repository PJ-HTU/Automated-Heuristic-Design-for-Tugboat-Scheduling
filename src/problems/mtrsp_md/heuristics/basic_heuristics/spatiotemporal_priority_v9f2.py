from src.problems.mtrsp_md.components import *
import math

def spatiotemporal_priority_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Priority Heuristic with Robust Feasibility Checking.
    
    Fixes feasibility by:
    1. Accurately tracking cumulative fuel and time for every tugboat.
    2. Validating base capacity constraints correctly.
    3. Ensuring all coalition members can reach the task within time windows.
    4. Verifying fuel sufficiency for the return trip to the specific home base.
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
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Precise State Simulation
    # base_usage: number of tugboats currently dispatched from each base
    base_usage = {}
    tug_states = []
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        base_usage[home_base] = base_usage.get(home_base, 0)
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = home_base # Start at base origin node (negative)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = home_base
            for tid in routes[k]:
                # Travel to task
                leg_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(leg_key, 0.0)
                curr_fuel += (travel_t * tug_betas[k] * tug_hp[k])
                
                # Service task
                start_t = task_start_times[tid]
                curr_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                curr_time = start_t + task_durations[tid-1]
                prev_node = tid
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 
            'node': curr_node, 
            'time': curr_time, 
            'fuel_used': curr_fuel, 
            'base': home_base, 
            'hp': tug_hp[k]
        })

    # 4. Evaluate Feasible Coalitions for Tasks
    task_candidates = []
    # Sort tasks by urgency (latest start time) to prioritize tight windows
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:20]: # Look-ahead limit for efficiency
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity Check (only if tugboat is starting its first task)
            if not routes[k]:
                b_idx = abs(tug['base']) - 1
                if base_usage[tug['base']] >= base_caps[b_idx]:
                    continue
            
            # C12/C13: Reachability and Time Window
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = tug['time'] + travel_time
            
            # Must be able to start before the window closes
            if arrival_time > task_tw_upper[t_idx]:
                continue
            
            # C14: Fuel Check (must include return trip to base)
            dest_node = num_tasks + abs(tug['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            
            added_fuel = (travel_time * tug_betas[k] * tug_hp[k]) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                         (return_travel_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel_used'] + added_fuel > tug_fuel_cap[k]:
                continue
                
            feasible_tugs_for_task.append({
                'id': k, 
                'hp': tug['hp'], 
                'arr': arrival_time, 
                'travel': travel_time,
                'cost': added_fuel
            })
            
        if not feasible_tugs_for_task:
            continue
            
        # Try to form the best coalition (Minimizing start time and fuel)
        # Sort tugs by arrival time to minimize task start time
        feasible_tugs_for_task.sort(key=lambda x: x['arr'])
        
        best_coalition = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for ft in feasible_tugs_for_task:
            best_coalition.append(ft)
            current_hp += ft['hp']
            max_arrival = max(max_arrival, ft['arr'])
            
            # Check C1 and C2
            if current_hp >= task_hp_req[t_idx]:
                if len(best_coalition) <= task_max_vessels[t_idx]:
                    # Found a valid coalition
                    start_time = max(max_arrival, task_tw_lower[t_idx])
                    
                    # Calculate priority: combination of urgency and cost
                    # Tasks that must start soon get higher priority
                    urgency = 1.0 / (task_tw_upper[t_idx] - start_time + 0.1)
                    cost_factor = sum(c['cost'] for c in best_coalition)
                    priority = urgency * 1000 - (cost_factor * 0.001)
                    
                    task_candidates.append({
                        'op': AppendTaskOperator([c['id'] for c in best_coalition], tid, start_time),
                        'priority': priority
                    })
                    break
                else:
                    # Exceeded max vessels before meeting HP; this coalition path is dead
                    break

    if not task_candidates:
        return None, {}

    # 5. Return the highest priority feasible operator
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    return task_candidates[0]['op'], {}