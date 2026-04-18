from src.problems.mtrsp_md.components import *
import math

def dynamic_synchronization_regret_a7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Synchronization & Regret-based Heuristic (DSR).
    
    Strategy:
    1. Identifies "Critical Coalitions" by calculating the regret cost between the 
       best and second-best available tugboat groups for each task.
    2. Incorporates Spatial Bottleneck Factors to balance base workloads.
    3. Prioritizes tasks that have a high risk of becoming infeasible due to 
       tightening time windows or base capacity exhaustion.
    """
    
    # 1. Extract environment parameters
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
    
    # Instance Stats
    spatial_bottleneck = problem_state.get('Spatial Bottleneck Factor', 1.0)
    
    EPS = 1e-5

    # 2. Track Base Load and Tugboat States
    base_usage = {-(b+1): 0 for b in range(num_bases)}
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in sol.routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_beta[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alpha[k] * tug_hp[k]
                c_time = sol.task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        
        tug_states.append({'node': c_node, 'time': c_time, 'fuel': c_fuel, 'base': home_base})

    # 3. Analyze Uncompleted Tasks
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    
    if not uncompleted:
        return None, {}

    task_scores = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            # Base capacity check for idle tugboats
            if not sol.routes[k] and base_usage[state['base']] >= base_caps[abs(state['base'])-1]:
                continue
            
            # Reachability
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            arr_time = state['time'] + t_travel
            if arr_time > task_tw_upper[t_idx] + EPS: continue
            
            # Return path
            dest_node = num_tasks + abs(state['base'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            t_return = time_matrix[ret_key]
            # Fuel check (Travel + Service + Return)
            f_req = (t_travel * tug_beta[k] * tug_hp[k] +
                     task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                     t_return * tug_beta[k] * tug_hp[k])
            
            if state['fuel'] + f_req > tug_fuel_cap[k] + EPS: continue
            
            # Potential start time
            earliest_s = max(arr_time, task_tw_lower[t_idx])
            if earliest_s + task_durations[t_idx] + t_return > horizon + EPS: continue
            
            feasible_tugs.append({
                'id': k,
                'earliest_s': earliest_s,
                'hp': tug_hp[k],
                'cost': f_req,
                'base_load': base_usage[state['base']] / base_caps[abs(state['base'])-1]
            })
            
        if not feasible_tugs: continue
        
        # Sort tugs by earliest start then cost
        feasible_tugs.sort(key=lambda x: (x['earliest_s'], x['cost']))
        
        # Find best coalition
        def get_coalition(tugs):
            group = []
            current_hp = 0.0
            max_start = 0.0
            for t in tugs:
                group.append(t['id'])
                current_hp += t['hp']
                max_start = max(max_start, t['earliest_s'])
                if current_hp >= task_min_hp[t_idx] - EPS:
                    if len(group) <= task_max_k[t_idx]:
                        # Re-verify return constraint for all with synchronized start
                        valid = True
                        for gid in group:
                            ret_t = time_matrix[f"{tid}_{num_tasks + abs(tug_base_map[gid])}"]
                            if max_start + task_durations[t_idx] + ret_t > horizon + EPS:
                                valid = False
                                break
                        if valid: return group, max_start, sum(t['cost'] for t in tugs[:len(group)])
                    break
            return None, None, None

        best_g, best_s, best_c = get_coalition(feasible_tugs)
        if not best_g: continue
        
        # Calculate Regret (Difference to second best group if we skip first tug)
        second_g, second_s, second_c = get_coalition(feasible_tugs[1:])
        regret = (second_c - best_c) if second_c else (best_c * 0.5) # Penalty for losing the task
        
        # Multi-factor scoring
        urgency = 1.0 - ((task_tw_upper[t_idx] - best_s) / horizon)
        completion_bonus = problem_state['penalty_weight'] / 1000.0
        
        # Dispersion/Base balance factor
        base_balance = 1.0 - (sum(base_usage[tug_base_map[gid]] for gid in best_g) / (len(best_g) * max(base_caps)))
        
        final_score = (regret * 0.3) + (urgency * 40.0) + (base_balance * 5.0) + completion_bonus
        
        task_scores.append({
            'op': AppendTaskOperator(best_g, tid, best_s),
            'score': final_score
        })

    if not task_scores:
        return None, {}

    # Select task with highest regret/urgency score
    task_scores.sort(key=lambda x: x['score'], reverse=True)
    return task_scores[0]['op'], {}