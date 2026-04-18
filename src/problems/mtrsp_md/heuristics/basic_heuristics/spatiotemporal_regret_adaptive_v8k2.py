from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatiotemporal_regret_adaptive_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    SpatioTemporal Regret Adaptive Heuristic (STRA).
    
    This heuristic focuses on 'Regret' logic—identifying tasks that will become 
    significantly more expensive if not served by their current best tugboat 
    coalition. It also balances spatial clustering to keep tugboats near 
    potential future tasks.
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

    # 3. Pre-calculate Tugboat States
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'beta': tug_betas[k], 'alpha': tug_alphas[k]
        })

    # 4. Evaluate Task Candidates with Regret Logic
    task_options = []
    
    # Analyze a window of tasks to find the one with the highest "penalty" for delay
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (essential for fuel and horizon)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_trip = (time_matrix[travel_key] * tug['beta'] * tug['hp']) + \
                     (task_durations[t_idx] * tug['alpha'] * tug['hp']) + \
                     (ret_time * tug['beta'] * tug['hp'])
            
            if tug['fuel'] + f_trip > tug_fuel_cap[k]: continue
            
            # Score this tug for this task: Spatio-temporal cost
            cost = (time_matrix[travel_key] * tug['beta'] * tug['hp']) + (start_time - tug['time']) * 10.0
            feasible_tugs.append({'id': k, 'hp': tug['hp'], 'arr': arr_time, 'cost': cost})

        if not feasible_tugs: continue

        # Build potential coalitions
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        coalitions = []
        # Greedy search for top 2 best distinct coalitions to calculate regret
        temp_tugs = list(feasible_tugs)
        for _ in range(2):
            current_coalition = []
            curr_hp = 0.0
            max_a = 0.0
            total_c = 0.0
            
            used_indices = []
            for i, ft in enumerate(temp_tugs):
                if len(current_coalition) >= task_max_vessels[t_idx]: break
                current_coalition.append(ft['id'])
                curr_hp += ft['hp']
                max_a = max(max_a, ft['arr'])
                total_c += ft['cost']
                used_indices.append(i)
                if curr_hp >= task_hp_req[t_idx]: break
            
            if curr_hp >= task_hp_req[t_idx]:
                s_time = max(max_a, task_tw_lower[t_idx])
                coalitions.append({'tugs': current_coalition, 'start': s_time, 'cost': total_c})
                # Remove the first tug of the best coalition to find a "second best" alternative
                if temp_tugs: temp_tugs.pop(0)
            else:
                break
        
        if coalitions:
            best_c = coalitions[0]
            # Regret is the cost difference between best and second best. 
            # If no second best, regret is high (task is at risk).
            regret = (coalitions[1]['cost'] - best_c['cost']) if len(coalitions) > 1 else 500.0
            
            # Urgency factor
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            
            # Final Task Score
            score = (regret * 0.5) + (urgency * 1000.0) - (best_c['cost'] * 0.1)
            task_options.append({'tid': tid, 'op': best_c, 'score': score})

    if not task_options:
        return None, {}

    # 5. Select the best task based on score
    task_options.sort(key=lambda x: x['score'], reverse=True)
    best_selection = task_options[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_selection['op']['tugs'],
        task_id=best_selection['tid'],
        start_time=best_selection['op']['start']
    ), {}