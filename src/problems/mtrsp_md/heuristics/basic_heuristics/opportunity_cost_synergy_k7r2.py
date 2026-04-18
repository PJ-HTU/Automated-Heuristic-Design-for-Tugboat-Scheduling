from src.problems.mtrsp_md.components import *
import math

def opportunity_cost_synergy_k7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Base Opportunity-Cost Synergy (MOCS) Heuristic.
    
    Synthesizes regret-based logic with resource-matching efficiency and 
    base-pressure awareness. It focuses on the delta between the best 
    and second-best assignment options (Regret-2) while preserving 
    high-HP assets for demanding tasks.
    """
    
    # 1. Data Extraction
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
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

    # 3. Tugboat and Base Status
    tug_states = []
    base_utilization = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugs):
        home_base = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_utilization[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                travel_time = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                curr_fuel += (travel_time * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'base': home_base, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Tasks using Regret and Synergy
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_utilization[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            # Reachability and Timing
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_l[t_idx])
            if start_time > task_tw_u[t_idx]: continue
            
            # Return Path and Horizon
            dest_node = num_tasks + abs(tug['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            total_duration = start_time + task_durations[t_idx] + time_matrix[return_key]
            if total_duration > horizon: continue
            
            # Fuel Consumption
            fuel_inc = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                       (time_matrix[return_key] * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + fuel_inc > tug['fuel_cap']: continue
            
            # Marginal cost for current leg (excluding return)
            marginal_cost = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                            (task_durations[t_idx] * tug_alphas[k] * tug_hp[k])
            
            feasible_tugs.append({
                'id': k, 'start': start_time, 'cost': marginal_cost, 
                'hp': tug['hp'], 'travel': time_matrix[travel_key]
            })

        if not feasible_tugs: continue

        # Find best and second-best coalitions (simplified regret)
        # Sort by cost-efficiency and temporal fit
        feasible_tugs.sort(key=lambda x: (x['cost'] / x['hp'], x['start']))
        
        def build_coalition(tugs_list):
            selected = []
            hp_sum = 0.0
            max_s = 0.0
            total_c = 0.0
            for t in tugs_list:
                if len(selected) >= task_max_vessels[t_idx]: break
                selected.append(t['id'])
                hp_sum += t['hp']
                max_s = max(max_s, t['start'])
                total_c += t['cost']
                if hp_sum >= task_hp_req[t_idx]: return {'ids': selected, 'start': max_s, 'cost': total_c, 'hp': hp_sum}
            return None

        best = build_coalition(feasible_tugs)
        if not best: continue
        
        # Second best: skip the most efficient tug from the first coalition
        second_best = build_coalition(feasible_tugs[1:])
        regret = (second_best['cost'] - best['cost']) if second_best else 5000.0 # High regret if only one option
        
        task_candidates.append({
            'tid': tid, 'best': best, 'regret': regret, 'num_feasible': len(feasible_tugs)
        })

    if not task_candidates:
        return None, {}

    # 5. Final Scoring with Multi-Factor Synergy
    best_op = None
    max_score = -float('inf')
    
    for cand in task_candidates:
        tid = cand['tid']
        t_idx = tid - 1
        best = cand['best']
        
        # S1: Regret and Urgency
        urgency = 1.0 - (task_tw_u[t_idx] - best['start']) / horizon
        regret_score = (cand['regret'] / 1000.0) * 5.0
        
        # S2: Resource Matching (Preserve high HP tugs)
        # Penalty if we use way more HP than needed
        hp_overkill = max(0, best['hp'] - task_hp_req[t_idx])
        matching_score = -2.0 * (hp_overkill / max(tug_hp))
        
        # S3: Base Pressure
        pressure_penalty = 0.0
        for kid in best['ids']:
            if not routes[kid]:
                b_id = tug_bases[kid]
                b_idx = abs(b_id) - 1
                load = base_utilization[b_id] / base_caps[b_idx]
                pressure_penalty += 4.0 * (load ** 2)

        # S4: Temporal Fit
        # Reward assignments that start earlier to leave room for future tasks
        temporal_score = 3.0 * (1.0 - best['start'] / horizon)

        total_score = (regret_score * 2.0) + (urgency * 8.0) + matching_score - pressure_penalty + temporal_score
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=best['ids'],
                task_id=tid,
                start_time=best['start']
            )

    return best_op, {}