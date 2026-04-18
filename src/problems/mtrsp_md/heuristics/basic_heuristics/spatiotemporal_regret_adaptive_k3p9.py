from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatiotemporal_regret_adaptive_k3p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    SpatioTemporal Regret Adaptive (STRA) Heuristic - Version k3p9.
    
    This heuristic focuses on 'Regret-based' task selection, prioritizing tasks that 
    have limited high-quality service windows. It combines this with a 
    Master-Support coalition strategy to optimize fuel while ensuring task completion.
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

    # 3. Calculate Tugboat States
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
            'b_id': home_base, 'hp': tug_hp[k], 'alpha': tug_alphas[k], 'beta': tug_betas[k]
        })

    # 4. Task Analysis: Find Best and Second Best Options per Task (Regret)
    task_proposals = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability & Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_t = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_t > horizon: continue
            
            # Fuel check
            f_trip = (time_matrix[travel_key] * tug['beta'] * tug['hp']) + \
                     (task_durations[t_idx] * tug['alpha'] * tug['hp']) + \
                     (ret_t * tug['beta'] * tug['hp'])
            
            if tug['fuel'] + f_trip > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_trip - (ret_t * tug['beta'] * tug['hp']) # Marginal fuel
            })

        if not feasible_tugs: continue
        
        # Build potential coalitions for this task
        # Strategy: Sort by (Arrival Time, then Cost)
        feasible_tugs.sort(key=lambda x: (x['arr'], x['cost']))
        
        # We look for the best coalition (earliest and cheapest)
        coalitions = []
        # Sample different 'Master' tugs to find diverse coalition options
        for i in range(min(len(feasible_tugs), 5)):
            master = feasible_tugs[i]
            selected = [master]
            cur_hp = master['hp']
            max_arr = master['arr']
            
            # Add support tugs
            for j in range(len(feasible_tugs)):
                if i == j: continue
                if cur_hp >= task_hp_req[t_idx] or len(selected) >= task_max_vessels[t_idx]:
                    break
                selected.append(feasible_tugs[j])
                cur_hp += feasible_tugs[j]['hp']
                max_arr = max(max_arr, feasible_tugs[j]['arr'])
            
            if cur_hp >= task_hp_req[t_idx]:
                start_t = max(max_arr, task_tw_lower[t_idx])
                total_cost = sum(s['cost'] for s in selected)
                coalitions.append({'tugs': [s['id'] for s in selected], 'start': start_t, 'cost': total_cost})
        
        if not coalitions: continue
        
        # Sort coalitions by a mix of time and cost
        coalitions.sort(key=lambda x: (x['start'] * 100 + x['cost']))
        
        # Calculate Regret: Difference in 'quality' between 1st and 2nd best coalition
        best_c = coalitions[0]
        regret = 0.0
        if len(coalitions) > 1:
            # Regret is based on temporal loss and cost increase
            next_c = coalitions[1]
            regret = (next_c['start'] - best_c['start']) * 50.0 + (next_c['cost'] - best_c['cost']) * 0.1
        else:
            # High regret if only one coalition is possible
            regret = 500.0 
            
        task_proposals.append({
            'tid': tid,
            'best_c': best_c,
            'regret': regret,
            'urgency': (horizon - task_tw_upper[t_idx]) / horizon
        })

    if not task_proposals:
        return None, {}

    # 5. Final Selection
    # Score = Regret + weighted Urgency - normalized Start Time
    # This prioritizes tasks that are about to lose their best option.
    best_task_proposal = None
    high_score = -float('inf')
    
    for prop in task_proposals:
        t_idx = prop['tid'] - 1
        # Normalize start time factor (0 to 1)
        time_factor = prop['best_c']['start'] / horizon
        
        # Scoring: Strong emphasis on Regret to ensure long-term feasibility
        score = (prop['regret'] * 1.2) + (prop['urgency'] * 100.0) - (time_factor * 30.0)
        
        # Small bonus for large HP tasks as they are harder to fit
        if task_hp_req[t_idx] > sum(tug_hp)/num_tugboats:
            score += 15.0

        if score > high_score:
            high_score = score
            best_task_proposal = prop

    if best_task_proposal:
        return AppendTaskOperator(
            tugboat_ids=best_task_proposal['best_c']['tugs'],
            task_id=best_task_proposal['tid'],
            start_time=best_task_proposal['best_c']['start']
        ), {}

    return None, {}