from src.problems.mtrsp_md.components import *
import math

def robust_regret_coalition_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Regret-Based Coalition Heuristic.
    Focuses on guaranteed feasibility for Multi-Base constraints.
    """
    # 1. Data Extraction
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_k = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    EPS = 1e-6

    # 2. Accurate State Reconstruction
    # Track base departures: tug_base_map uses -1, -2...
    base_usage = {b: 0 for b in range(-num_bases, 0)}
    tug_states = []
    
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in sol.routes[k]:
                t_idx = tid - 1
                # Transit to task
                transit_key = f"{prev_node}_{tid}"
                transit_time = time_matrix.get(transit_key, 0.0)
                curr_fuel += transit_time * tug_beta[k] * tug_hp[k]
                
                # Service
                start_time = sol.task_start_times[tid]
                curr_fuel += task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
                curr_time = start_time + task_durations[t_idx]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'base': home_base, 'hp': tug_hp[k]
        })

    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    # 3. Evaluate Tasks
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            
            # Base Capacity check: Only if tug is starting its first task
            if state['time'] < EPS and base_usage[state['base']] >= base_caps[abs(state['base'])-1]:
                continue
            
            # Reachability
            move_key = f"{state['node']}_{tid}"
            if move_key not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[move_key]
            actual_start = max(arr_time, task_tw_lower[t_idx])
            
            # Time Window & Horizon Check
            if actual_start > task_tw_upper[t_idx] + EPS: continue
            finish_time = actual_start + task_durations[t_idx]
            
            # Return Trip Check (Must always be able to get home)
            home_node = num_tasks + abs(state['base'])
            return_key = f"{tid}_{home_node}"
            if return_key not in time_matrix: continue
            
            if finish_time + time_matrix[return_key] > horizon + EPS: continue
            
            # Fuel Check (Including the mandatory return trip)
            f_to = time_matrix[move_key] * tug_beta[k] * tug_hp[k]
            f_srv = task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
            f_back = time_matrix[return_key] * tug_beta[k] * tug_hp[k]
            
            if state['fuel'] + f_to + f_srv + f_back > tug_fuel_cap[k] + EPS:
                continue
                
            feasible_tugs_for_task.append({
                'id': k, 'arr': arr_time, 'cost': f_to + f_srv, 'hp': state['hp']
            })

        if not feasible_tugs_for_task: continue

        # Build Coalitions Greedily (Smallest cost-efficient group)
        feasible_tugs_for_task.sort(key=lambda x: x['cost'] / x['hp'])
        
        coalitions = []
        # Try to find at least two best coalitions for regret
        for start_idx in range(min(3, len(feasible_tugs_for_task))):
            current_coalition = []
            cum_hp = 0.0
            max_arr = 0.0
            total_c = 0.0
            
            for i in range(start_idx, len(feasible_tugs_for_task)):
                t = feasible_tugs_for_task[i]
                current_coalition.append(t['id'])
                cum_hp += t['hp']
                max_arr = max(max_arr, t['arr'])
                total_c += t['cost']
                
                if cum_hp >= task_min_hp[t_idx] - EPS:
                    if len(current_coalition) <= task_max_k[t_idx]:
                        start_time = max(max_arr, task_tw_lower[t_idx])
                        coalitions.append({'tugs': current_coalition, 'cost': total_c, 'start': start_time})
                    break
        
        if coalitions:
            coalitions.sort(key=lambda x: x['cost'])
            best = coalitions[0]
            regret = (coalitions[1]['cost'] - best['cost']) if len(coalitions) > 1 else 1000.0
            
            # Priority Score: Regret + Temporal Urgency
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            score = regret + (urgency * 500.0)
            
            task_candidates.append({
                'score': score,
                'op': AppendTaskOperator(best['tugs'], tid, best['start'])
            })

    if not task_candidates:
        return None, {}

    # 4. Return Best Scored Task
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}