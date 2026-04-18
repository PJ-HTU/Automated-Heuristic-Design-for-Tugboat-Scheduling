from src.problems.mtrsp_md.components import *
import math

def regret_driven_feasible_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Regret-Driven Feasible Heuristic (RDFH).
    
    Fixes feasibility issues by:
    1. Correctly accounting for the 'return-to-base' fuel delta.
    2. Synchronizing start times for collaborative tugboats.
    3. Strict base capacity tracking.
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

    # 3. Calculate Current Tugboat States (Node, Time, Fuel Consumed)
    tug_states = []
    # Base ID is negative (-1, -2...). Map to index for capacity checks.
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
                # Service task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'beta': tug_betas[k], 'alpha': tug_alphas[k]
        })

    # 4. Evaluate Candidates
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity Check (only if tugboat is starting its first task)
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # C12/C13: Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            # C11: Return Path Check (Must be able to return to home base within horizon)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            # C14: Fuel Check (Total = Current + Travel to T + Service T + Return to Base)
            # IMPORTANT: We must subtract the 'old' return fuel if the tug was already on a route,
            # but since we calculate current fuel without the return leg in Step 3, we just add the new legs.
            f_needed = (time_matrix[travel_key] * tug['beta'] * tug['hp']) + \
                       (task_durations[t_idx] * tug['alpha'] * tug['hp']) + \
                       (time_matrix[ret_key] * tug['beta'] * tug['hp'])
            
            if tug['fuel'] + f_needed > tug_fuel_cap[k]: continue
            
            # If all checks pass, tug is a candidate for this task
            cost = time_matrix[travel_key] * tug['beta'] * tug['hp']
            feasible_tugs.append({'id': k, 'hp': tug['hp'], 'arr': arr_time, 'cost': cost})

        if not feasible_tugs: continue
        
        # Try to form coalitions (Regret-2 logic)
        feasible_tugs.sort(key=lambda x: x['cost'])
        coalitions = []
        
        # Greedy search for 2 best distinct coalitions
        search_list = list(feasible_tugs)
        for _ in range(2):
            c_tugs, c_hp, c_max_arr, c_cost = [], 0.0, 0.0, 0.0
            used_indices = []
            for i, ft in enumerate(search_list):
                if len(c_tugs) >= task_max_vessels[t_idx]: break
                c_tugs.append(ft['id'])
                c_hp += ft['hp']
                c_max_arr = max(c_max_arr, ft['arr'])
                c_cost += ft['cost']
                used_indices.append(i)
                if c_hp >= task_hp_req[t_idx]: break
            
            if c_hp >= task_hp_req[t_idx]:
                start_time = max(c_max_arr, task_tw_lower[t_idx])
                # Double check planning horizon for the latest arrival in coalition
                if start_time + task_durations[t_idx] <= horizon:
                    coalitions.append({'tugs': c_tugs, 'start': start_time, 'cost': c_cost})
                # Remove best tug to find a different alternative for regret calculation
                if search_list: search_list.pop(0)
            else:
                break

        if coalitions:
            best = coalitions[0]
            # Regret calculation: difference in cost to next best option
            regret = (coalitions[1]['cost'] - best['cost']) if len(coalitions) > 1 else 1000.0
            # Higher score = higher priority
            score = regret - (best['cost'] * 0.05) - (best['start'] * 2.0)
            task_candidates.append({'tid': tid, 'op': best, 'score': score})

    if not task_candidates:
        return None, {}

    # 5. Select best via score
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    winner = task_candidates[0]
    
    return AppendTaskOperator(
        tugboat_ids=winner['op']['tugs'],
        task_id=winner['tid'],
        start_time=winner['op']['start']
    ), {}