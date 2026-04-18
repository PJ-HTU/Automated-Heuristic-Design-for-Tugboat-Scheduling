from src.problems.mtrsp_md.components import *
import math

def regret_synergy_mb_v2_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Base Regret-based Synergy Heuristic (MB-RSH).
    Ensures feasibility by strictly validating:
    - Synchronized start times for collaborative tasks.
    - Fuel capacity including the mandatory return-to-base leg.
    - Base departure limits (delta-b).
    - Time-window and planning horizon constraints.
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

    # 3. Calculate Current Resource State
    tug_states = []
    # Base indices in problem are -1, -2... base_caps is 0-indexed.
    base_departure_count = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugs):
        home_base = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_departure_count[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_time = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                curr_fuel += (travel_time * tug_betas[k] * tug_hp[k])
                # Service task
                curr_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'base': home_base, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Task Candidates
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity Check (only if tugboat hasn't started a route yet)
            if not routes[k]:
                b_idx = abs(tug['base']) - 1
                if base_departure_count[tug['base']] >= base_caps[b_idx]:
                    continue
            
            # C12: Travel and Arrival
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest possible start for this specific tug
            earliest_start = max(arr_time, task_tw_l[t_idx])
            
            # C10: Check if arrival is already past latest start
            if earliest_start > task_tw_u[t_idx] + 1e-6: continue
            
            # Pre-calculate mandatory return leg for fuel/time check
            dest_node = num_tasks + abs(tug['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            return_time = time_matrix[return_key]
            
            # Basic fuel check (marginal)
            marginal_fuel = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                            (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                            (return_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + marginal_fuel > tug['fuel_cap'] + 1e-6: continue
            
            feasible_tugs.append({
                'id': k, 'earliest_start': earliest_start, 
                'fuel_inc_no_return': (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]),
                'return_fuel': return_time * tug_betas[k] * tug_hp[k],
                'return_time': return_time,
                'hp': tug['hp']
            })

        if not feasible_tugs: continue

        # Sort tugs by efficiency (cost per HP) and availability
        feasible_tugs.sort(key=lambda x: (x['earliest_start'], x['fuel_inc_no_return'] / x['hp']))

        def build_feasible_coalition(available_tugs):
            selected = []
            current_hp = 0.0
            max_arrival = 0.0
            
            for t in available_tugs:
                selected.append(t)
                current_hp += t['hp']
                max_arrival = max(max_arrival, t['earliest_start'])
                
                if current_hp >= task_hp_req[t_idx] - 1e-6:
                    # Final validation for the coalition at the synchronized start time
                    start_time = max_arrival
                    if start_time > task_tw_u[t_idx] + 1e-6: return None
                    if len(selected) > task_max_vessels[t_idx]: return None
                    
                    # Check C11 (Planning Horizon) and C14 (Fuel) for all members
                    for s_tug in selected:
                        if start_time + task_durations[t_idx] + s_tug['return_time'] > horizon + 1e-6:
                            return None
                        # Correct fuel check: current + leg to task + service + leg to base
                        total_f = tug_states[s_tug['id']]['fuel'] + s_tug['fuel_inc_no_return'] + s_tug['return_fuel']
                        if total_f > tug_states[s_tug['id']]['fuel_cap'] + 1e-6:
                            return None
                    
                    return {'ids': [s['id'] for s in selected], 'start': start_time, 'hp': current_hp}
            return None

        best = build_feasible_coalition(feasible_tugs)
        if not best: continue
        
        # Calculate Regret (difference in start time or cost proxy)
        second_best = build_feasible_coalition(feasible_tugs[1:])
        regret = (second_best['start'] - best['start']) if second_best else 10.0
        
        task_candidates.append({'tid': tid, 'best': best, 'regret': regret})

    if not task_candidates:
        return None, {}

    # 5. Select Best Operator
    best_op = None
    max_score = -float('inf')
    
    for cand in task_candidates:
        tid = cand['tid']
        t_idx = tid - 1
        best = cand['best']
        
        # Strategic Scoring
        # 1. High Regret tasks first
        # 2. Earlier start times preferred
        # 3. Tasks with tighter windows (urgency)
        urgency = 1.0 - (task_tw_u[t_idx] - best['start']) / horizon
        temporal_fit = 1.0 - (best['start'] / horizon)
        
        score = (cand['regret'] * 5.0) + (urgency * 10.0) + (temporal_fit * 5.0)
        
        # Small penalty for HP overkill to save big tugs
        hp_efficiency = task_hp_req[t_idx] / best['hp']
        score += hp_efficiency * 2.0

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=best['ids'],
                task_id=tid,
                start_time=best['start']
            )

    return best_op, {}