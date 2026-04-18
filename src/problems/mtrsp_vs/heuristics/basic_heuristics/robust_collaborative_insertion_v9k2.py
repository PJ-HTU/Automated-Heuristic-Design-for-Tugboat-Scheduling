import math
from typing import List, Dict, Tuple, Union, Optional

def robust_collaborative_insertion_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that prioritizes feasibility by checking fuel, 
    timing (including return to depot), and horsepower requirements.
    """
    # 1. Extract State and Parameters
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    dist_mtx = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values']
    rho = problem_state['speed_power_coefficients']
    horizon = problem_state['planning_horizon']
    
    # 2. Identify Unsolved Tasks (Priority: High HP, then Early Deadline)
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    if not unsolved_tasks:
        return None, algorithm_data
    unsolved_tasks.sort(key=lambda t: (-task_min_hp[t-1], task_tw_l[t-1]))

    def calculate_fuel(tug_id, dist, speed_idx, is_service=False):
        coeff = tug_alpha[tug_id] if is_service else tug_beta[tug_id]
        # Fuel = coeff * HP * duration * (v^2/1000) 
        # Duration = dist / speed
        # Formula simplified: coeff * HP * dist * speed / 1000
        return coeff * tug_hp[tug_id] * dist * (speed_vals[speed_idx]**2 / 1000.0)

    def get_tug_status(tug_id):
        route = sol.routes[tug_id]
        current_fuel = 0.0
        # Calculate existing fuel consumption
        prev_node = 0
        curr_time = 0.0
        
        for i, node in enumerate(route):
            # Transit to node
            t_speed = sol.transit_speeds.get((tug_id, prev_node if i > 0 else -1, node), 1)
            d_trans = dist_mtx.get(f"{prev_node}_{node}", 0.0)
            current_fuel += calculate_fuel(tug_id, d_trans, t_speed, False)
            
            # Service at node
            s_speed = sol.task_service_speeds[node]
            s_start = sol.task_start_times[node]
            d_serv = task_dist[node-1]
            current_fuel += calculate_fuel(tug_id, d_serv, s_speed, True)
            
            curr_time = s_start + (d_serv / speed_vals[s_speed])
            prev_node = node
            
        return prev_node, curr_time, current_fuel

    # 3. Main Insertion Loop
    for task_id in unsolved_tasks:
        min_hp_needed = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        
        # Evaluate all tugboats for this specific task
        candidates = []
        for k in range(num_tugs):
            last_node, ready_time, fuel_spent = get_tug_status(k)
            dist_to = dist_mtx.get(f"{last_node}_{task_id}", 99999.0)
            
            # Check feasibility for each transit speed
            for ts in [1, 2, 0]: # Try Medium, then Fast, then Slow
                arr_time = ready_time + (dist_to / speed_vals[ts])
                if arr_time <= task_tw_u[task_id-1]:
                    fuel_to = calculate_fuel(k, dist_to, ts, False)
                    candidates.append({
                        'id': k, 'arr': arr_time, 'fuel_to': fuel_to, 
                        'fuel_spent': fuel_spent, 'last_node': last_node, 'ts': ts
                    })
                    break # Take the first speed that works for arrival
        
        if not candidates: continue
        
        # Sort candidates by arrival time to minimize waiting
        candidates.sort(key=lambda x: x['arr'])
        
        # Try to build a team
        selected = []
        total_hp = 0.0
        for cand in candidates:
            selected.append(cand)
            total_hp += tug_hp[cand['id']]
            if total_hp >= min_hp_needed: break
            
        if total_hp >= min_hp_needed and len(selected) <= max_tugs:
            # Synchronize Start Time
            actual_start = max(task_tw_l[task_id-1], max(c['arr'] for c in selected))
            
            # Check if this start time is feasible for all (within TW)
            if actual_start <= task_tw_u[task_id-1]:
                # Pick service speed (prefer medium for balance)
                for ss in [1, 0, 2]:
                    serv_dur = task_dist[task_id-1] / speed_vals[ss]
                    finish_t = actual_start + serv_dur
                    
                    # Final Feasibility Check: Can every tug return to depot and stay under fuel?
                    all_feasible = True
                    tug_transit_to = []
                    for c in selected:
                        f_serv = calculate_fuel(c['id'], task_dist[task_id-1], ss, True)
                        # Dist to depot (node num_tasks + 1)
                        dist_depot = dist_mtx.get(f"{task_id}_{num_tasks+1}", 0.0)
                        # Assume medium speed for return to depot check
                        f_ret = calculate_fuel(c['id'], dist_depot, 1, False)
                        ret_time = finish_t + (dist_depot / speed_vals[1])
                        
                        if (c['fuel_spent'] + c['fuel_to'] + f_serv + f_ret > tug_fuel_cap[c['id']]) or (ret_time > horizon):
                            all_feasible = False
                            break
                        tug_transit_to.append(c['ts'])
                    
                    if all_feasible:
                        return AppendTaskOperator(
                            tugboat_ids=[c['id'] for c in selected],
                            task_id=task_id,
                            start_time=actual_start,
                            service_speed=ss,
                            transit_speeds_to=tug_transit_to,
                            transit_speeds_from=[1] * len(selected)
                        ), algorithm_data

    return None, algorithm_data