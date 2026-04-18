from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_regret_coalition_v8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-Informed Coalition (STRIC).
    
    Synthesizes regret-based lookahead with resource-preservation costs to 
    handle complex multi-base constraints and collaborative task requirements.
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

    # 3. Tugboat Status and Base Load
    tug_states = []
    base_usage = {b: 0 for b in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'is_new': (len(routes[k]) == 0)
        })

    # 4. Evaluate Candidates for Regret Calculation
    # We look at the most urgent tasks and calculate their best and second best potential coalitions
    task_proposals = []
    
    # Heuristic: Sort by slack (latest start - earliest possible arrival)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    eval_subset = uncompleted[:min(len(uncompleted), 15)]
    
    for tid in eval_subset:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if tug['is_new'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                    (ret_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Marginal cost: fuel for transit and service, plus a "Resource Preservation" penalty
            # Penalty is higher for using high-HP tugs on low-HP tasks
            hp_waste_penalty = max(0, tug_hp[k] - task_hp_req[t_idx]) * 0.5
            cost = (f_req - (ret_time * tug_betas[k] * tug_hp[k])) + hp_waste_penalty
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 'cost': cost
            })

        if not feasible_tugs: continue
        
        # Determine best coalitions for this task
        possible_coalitions = []
        # Use a greedy approach to find multiple coalition options
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        # Try different starting tugs to generate diverse coalitions
        for i in range(min(len(feasible_tugs), 5)):
            current_coalition = []
            current_hp = 0.0
            max_arr = 0.0
            total_cost = 0.0
            
            # Start with i-th best tug and fill up
            for j in range(i, len(feasible_tugs)):
                ft = feasible_tugs[j]
                if len(current_coalition) >= task_max_vessels[t_idx]: break
                current_coalition.append(ft['id'])
                current_hp += ft['hp']
                max_arr = max(max_arr, ft['arr'])
                total_cost += ft['cost']
                if current_hp >= task_hp_req[t_idx]: break
            
            if current_hp >= task_hp_req[t_idx]:
                sync_start = max(max_arr, task_tw_lower[t_idx])
                if sync_start <= task_tw_upper[t_idx]:
                    possible_coalitions.append({'tugs': current_coalition, 'start': sync_start, 'cost': total_cost})
        
        if possible_coalitions:
            possible_coalitions.sort(key=lambda x: x['cost'])
            best = possible_coalitions[0]
            # Regret is the difference to the second best coalition (or a high penalty if none)
            regret = (possible_coalitions[1]['cost'] - best['cost']) if len(possible_coalitions) > 1 else 500.0
            
            # Scoring: Combination of Urgency, Regret, and Efficiency
            urgency_score = (horizon - (task_tw_upper[t_idx] - best['start'])) / horizon
            efficiency_score = 1000.0 / (best['cost'] + 1.0)
            
            # Final Score: High regret and high urgency tasks prioritized
            total_score = (regret * 0.4) + (urgency_score * 300.0) + (efficiency_score * 0.3)
            task_proposals.append((total_score, best, tid))

    if not task_proposals:
        return None, {}

    # 5. Execute Best Proposal
    task_proposals.sort(key=lambda x: x[0], reverse=True)
    best_choice = task_proposals[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_choice[1]['tugs'],
        task_id=best_choice[2],
        start_time=best_choice[1]['start']
    ), {}