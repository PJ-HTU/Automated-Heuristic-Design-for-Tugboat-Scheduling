from src.problems.mtrsp_md.components import *
import math

def dual_layer_bottleneck_v7m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dual-Layer Bottleneck & Return Synergy Heuristic (DLB-RSH).
    
    Strategy:
    1. Identify 'Bottleneck Tasks' by combining time window urgency with 
       fleet-wide reachability (scarcity).
    2. Evaluate tugboat coalitions based on 'Return Synergy' - favoring moves 
       that align with the tugboat's home base trajectory.
    3. Use a Resource-to-Fuel efficiency ratio for collaborative task assignments.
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
    
    EPS = 1e-6

    # 2. Track Base Usage and Tugboat States
    base_usage = {-(b+1): 0 for b in range(num_bases)}
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        total_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in sol.routes[k]:
                t_travel = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                total_fuel += t_travel * tug_beta[k] * tug_hp[k]
                start_t = sol.task_start_times[tid]
                duration = task_durations[tid-1]
                total_fuel += duration * tug_alpha[k] * tug_hp[k]
                curr_time = start_t + duration
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'k': k, 'node': curr_node, 'time': curr_time,
            'fuel_rem': tug_fuel_cap[k] - total_fuel,
            'base': home_base, 'is_active': len(sol.routes[k]) > 0
        })

    # 3. Analyze Uncompleted Tasks for Bottlenecks
    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    task_bottleneck_stats = {}
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_count = 0
        for k in range(num_tugboats):
            state = tug_states[k]
            # Basic feasibility check (Time and Reachability)
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            if state['time'] + time_matrix[travel_key] <= task_tw_upper[t_idx] + EPS:
                feasible_count += 1
        
        # Scarcity: Inverse of how many tugs can reach it
        scarcity = 1.0 / (feasible_count + 0.1)
        # Urgency: How late is the window relative to horizon
        urgency = (horizon - task_tw_upper[t_idx]) / horizon
        task_bottleneck_stats[tid] = scarcity * 0.5 + urgency * 0.5

    # 4. Candidate Generation with Synergy Scoring
    candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        potential_tugs = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            # Base Capacity check for first departure
            if not state['is_active'] and base_usage[state['base']] >= base_caps[abs(state['base'])-1]:
                continue
            
            # Path Analysis
            travel_key = f"{state['node']}_{tid}"
            return_key = f"{tid}_{num_tasks + abs(state['base'])}"
            if travel_key not in time_matrix or return_key not in time_matrix:
                continue
            
            t_travel = time_matrix[travel_key]
            t_return = time_matrix[return_key]
            arr_time = state['time'] + t_travel
            start_time = max(arr_time, task_tw_lower[t_idx])
            finish_time = start_time + task_durations[t_idx]
            
            if start_time > task_tw_upper[t_idx] + EPS or finish_time + t_return > horizon + EPS:
                continue
            
            fuel_req = (t_travel * tug_beta[k] * tug_hp[k] + 
                        task_durations[t_idx] * tug_alpha[k] * tug_hp[k] + 
                        t_return * tug_beta[k] * tug_hp[k])
            
            if fuel_req > state['fuel_rem'] + EPS:
                continue
                
            # Synergy: Does this task bring us closer to home than our current node?
            # Or is it a 'cheap' detour?
            dist_to_home_from_curr = time_matrix.get(f"{state['node']}_{num_tasks+abs(state['base'])}", horizon)
            return_synergy = max(0, (dist_to_home_from_curr - t_return) / (dist_to_home_from_curr + 0.1))
            
            potential_tugs.append({
                'id': k, 'start': start_time, 'hp': tug_hp[k],
                'synergy': return_synergy, 'cost': fuel_req - (t_return * tug_beta[k] * tug_hp[k])
            })

        if not potential_tugs: continue
        
        # Sort tugs by a blend of Synergy and Earliest Start
        potential_tugs.sort(key=lambda x: (-x['synergy'], x['start']))
        
        # Build Coalition
        selected_tugs = []
        total_hp = 0.0
        max_start = 0.0
        for pt in potential_tugs:
            selected_tugs.append(pt['id'])
            total_hp += pt['hp']
            max_start = max(max_start, pt['start'])
            
            if total_hp >= task_min_hp[t_idx] - EPS:
                if len(selected_tugs) <= task_max_k[t_idx]:
                    # Final feasibility check for all in coalition at max_start
                    valid_coalition = True
                    for sid in selected_tugs:
                        home = tug_base_map[sid]
                        if max_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(home)}"] > horizon + EPS:
                            valid_coalition = False; break
                    
                    if valid_coalition:
                        # Global Score = Task Bottleneck * Weight + Coalition Synergy
                        avg_synergy = sum(pt['synergy'] for pt in potential_tugs if pt['id'] in selected_tugs) / len(selected_tugs)
                        score = task_bottleneck_stats[tid] * 2.0 + avg_synergy
                        candidates.append({
                            'op': AppendTaskOperator(selected_tugs, tid, max_start),
                            'score': score
                        })
                break
            if len(selected_tugs) >= task_max_k[t_idx]: break

    if not candidates:
        return None, {}

    # 5. Return the highest scoring candidate
    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates[0]['op'], {}