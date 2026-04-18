from src.problems.mtrsp_md.components import *
import math

def robust_regret_coalition_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatio-Temporal Regret-based Coalition (RSTRC) Heuristic.
    
    Fixes:
    - Strict base capacity tracking (departures = arrivals).
    - Synchronized arrival times for collaborative tasks.
    - Comprehensive fuel consumption validation (service + transit).
    - Horizon and Time Window boundary safety.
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

    # 3. Precise Tugboat State Calculation
    tug_states = []
    # Base capacity is consumed if a tugboat has any tasks in its route
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service at task
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                # Time update
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'hp': tug_hp[k], 'base': b_id})

    # 4. Evaluate Task Candidates
    task_evaluation = []
    EPS = 1e-6 # Epsilon for numerical stability
    
    for tid in uncompleted:
        t_idx = tid - 1
        hp_req = task_hp_req[t_idx]
        
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            b_id = tug['base']
            
            # C7 & C8: Base Capacity Check
            # If tugboat is starting its first task, check if base has spare capacity
            if not routes[k] and base_usage[b_id] >= base_caps[abs(b_id)-1]:
                continue
            
            # C12: Travel to Task
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            arr_time = tug['time'] + time_matrix[travel_key]
            
            # C10: Time Window Upper Bound
            if arr_time > task_tw_upper[t_idx] + EPS: continue
            
            # C4 & C9: Return to Home Base Node (n - b)
            ret_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            ret_travel_t = time_matrix[ret_key]
            
            # Calculate potential service start
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            # C11: Planning Horizon Check (Start + Service + Return)
            if earliest_start + task_durations[t_idx] + ret_travel_t > horizon + EPS:
                continue
                
            # C14: Fuel Consumption Check
            service_fuel = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            transit_to_fuel = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            transit_back_fuel = ret_travel_t * tug_betas[k] * tug_hp[k]
            total_fuel_needed = tug['fuel'] + transit_to_fuel + service_fuel + transit_back_fuel
            
            if total_fuel_needed > tug_fuel_cap[k] + EPS:
                continue
            
            # If all checks pass, this tugboat is a candidate
            # Efficiency metric: fuel cost per unit of horsepower provided
            efficiency = (transit_to_fuel + service_fuel + transit_back_fuel) / (tug_hp[k])
            feasible_tugs.append({
                'id': k, 
                'arr': arr_time, 
                'hp': tug_hp[k], 
                'eff': efficiency,
                'start': earliest_start
            })
            
        if not feasible_tugs: continue
        
        # Step B: Coalition Building (Greedy by Efficiency)
        feasible_tugs.sort(key=lambda x: x['eff'])
        
        coalitions = []
        # Find up to 2 distinct coalitions for regret calculation
        for start_idx in range(min(2, len(feasible_tugs))):
            current_coalition = []
            c_hp = 0.0
            c_max_arr = 0.0
            
            for i in range(start_idx, len(feasible_tugs)):
                if len(current_coalition) >= task_max_vessels[t_idx]: break
                t_info = feasible_tugs[i]
                current_coalition.append(t_info)
                c_hp += t_info['hp']
                c_max_arr = max(c_max_arr, t_info['arr'])
                if c_hp >= hp_req - EPS: break
            
            if c_hp >= hp_req - EPS:
                # Synchronized start time for all tugboats in coalition
                final_start = max(c_max_arr, task_tw_lower[t_idx])
                
                # Check if this synchronized start still allows everyone to return to base
                valid_coalition = True
                total_eff = 0.0
                for c_tug in current_coalition:
                    k = c_tug['id']
                    ret_node = num_tasks + abs(tug_bases[k])
                    ret_key = f"{tid}_{ret_node}"
                    if final_start + task_durations[t_idx] + time_matrix[ret_key] > horizon + EPS:
                        valid_coalition = False
                        break
                    total_eff += c_tug['eff']
                
                if valid_coalition:
                    # Score: Prioritize early tasks and efficient coalitions
                    urgency = (horizon - task_tw_upper[t_idx]) / horizon
                    score = 2000.0 - (final_start * 5.0) - (total_eff * 0.05) + (urgency * 100.0)
                    coalitions.append({
                        'tugs': [c['id'] for c in current_coalition], 
                        'start': final_start, 
                        'score': score
                    })

        if coalitions:
            best_c = coalitions[0]
            # Regret is difference between best and second best option
            regret = (best_c['score'] - coalitions[1]['score']) if len(coalitions) > 1 else (best_c['score'] * 0.2)
            task_evaluation.append({
                'tid': tid, 
                'op': AppendTaskOperator(best_c['tugs'], tid, best_c['start']),
                'regret': regret
            })

    # 5. Execute Best Operator
    if not task_evaluation:
        return None, {}

    # Sort by regret descending
    task_evaluation.sort(key=lambda x: x['regret'], reverse=True)
    
    return task_evaluation[0]['op'], {}