import math
from typing import List, Dict, Tuple, Union, Optional

def bottleneck_aware_feasible_insertion_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic focusing on strict feasibility for fuel and time constraints.
    Strategy:
    1. Bottleneck ranking based on HP and Time Window tightness.
    2. Multi-tugboat collaborative check with explicit fuel and return-to-depot verification.
    3. Selection of transit speeds and service speeds that respect the planning horizon.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    speed_vals = problem_state['speed_values']
    rho = problem_state['speed_power_coefficients']
    
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 1. Rank unsolved tasks by bottleneck score
    task_scores = []
    for t_idx in unsolved_tasks:
        s = t_idx - 1
        tw_width = max(0.1, problem_state['task_time_window_upper'][s] - problem_state['task_time_window_lower'][s])
        hp_demand = problem_state['task_min_horsepower'][s]
        # HP demand relative to average tug capacity + TW tightness
        score = (hp_demand / 5000.0) + (problem_state['planning_horizon'] / tw_width)
        task_scores.append((score, t_idx))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 2. Try to insert tasks
    for _, task_id in task_scores:
        s_idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][s_idx]
        max_tugs = problem_state['task_max_tugs'][s_idx]
        a_s = problem_state['task_time_window_lower'][s_idx]
        b_s = problem_state['task_time_window_upper'][s_idx]
        d_s = problem_state['task_service_distance'][s_idx]

        # Pre-calculate current state of each tugboat
        tug_states = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            # Calculate current fuel used
            fuel_used = 0.0
            curr_time = 0.0
            prev_node = -1 # Depot start
            
            # Reconstruct current tugboat status (time and fuel)
            temp_prev = -1
            for r_task in route:
                # Transit to r_task
                d_trans = problem_state['distance_matrix'].get(f"{temp_prev}_{r_task}", 0.0)
                v_trans_idx = current_sol.transit_speeds.get((k, temp_prev, r_task), 1)
                fuel_used += problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * (d_trans / speed_vals[v_trans_idx]) * rho[v_trans_idx]
                curr_time = max(curr_time + d_trans / speed_vals[v_trans_idx], current_sol.task_start_times[r_task])
                
                # Service r_task
                v_serv_idx = current_sol.task_service_speeds[r_task]
                d_serv = problem_state['task_service_distance'][r_task-1]
                fuel_used += problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * (d_serv / speed_vals[v_serv_idx]) * rho[v_serv_idx]
                curr_time += d_serv / speed_vals[v_serv_idx]
                temp_prev = r_task
            
            last_node = route[-1] if route else -1
            dist_to = problem_state['distance_matrix'].get(f"{last_node}_{task_id}", 999.0)
            dist_back = problem_state['distance_matrix'].get(f"{task_id}_{num_tasks+1}", 999.0)
            
            tug_states.append({
                'id': k, 'curr_time': curr_time, 'fuel_used': fuel_used,
                'dist_to': dist_to, 'dist_back': dist_back,
                'hp': problem_state['tugboat_horsepower'][k],
                'f_cap': problem_state['tugboat_fuel_capacity'][k],
                'alpha': problem_state['tugboat_alpha'][k],
                'beta': problem_state['tugboat_beta'][k]
            })

        # Try speeds: prefer medium (1) for efficiency, then slow (0), then fast (2)
        for s_speed in [1, 0, 2]:
            v_s = speed_vals[s_speed]
            t_s = d_s / v_s
            
            # Evaluate which tugs can reach the task and return to depot safely
            viable_tugs = []
            for ts in tug_states:
                # Check if even at max speed tug can reach before window ends
                if ts['curr_time'] + (ts['dist_to'] / speed_vals[2]) > b_s:
                    continue
                
                # Calculate minimum fuel to perform this task (using slow transit)
                # and return to depot (using slow transit)
                f_serv = ts['alpha'] * ts['hp'] * t_s * rho[s_speed]
                # Conservative check: can we return to depot within horizon?
                # T_arrival_at_task + T_service + T_return <= planning_horizon
                min_arrival = ts['curr_time'] + (ts['dist_to'] / speed_vals[2])
                if min_arrival + t_s + (ts['dist_back'] / speed_vals[2]) > problem_state['planning_horizon']:
                    continue
                
                viable_tugs.append(ts)
            
            # Sort viable tugs by arrival time at medium speed
            viable_tugs.sort(key=lambda x: x['curr_time'] + x['dist_to']/speed_vals[1])
            
            selected = []
            total_hp = 0.0
            for vt in viable_tugs:
                selected.append(vt)
                total_hp += vt['hp']
                if total_hp >= min_hp: break
                if len(selected) >= max_tugs: break
            
            if total_hp >= min_hp:
                # Determine earliest possible start time (max of all arrivals and a_s)
                # We'll use speed level 1 (medium) for transit to if possible
                trans_to_lvls = []
                arrival_times = []
                for st in selected:
                    # Choose transit speed: slowest that meets b_s
                    best_v = 2
                    for v_l in [0, 1, 2]:
                        if st['curr_time'] + (st['dist_to'] / speed_vals[v_l]) <= b_s:
                            best_v = v_l
                            break
                    arrival_times.append(st['curr_time'] + (st['dist_to'] / speed_vals[best_v]))
                    trans_to_lvls.append(best_v)
                
                start_time = max(max(arrival_times), a_s)
                
                # Final Feasibility Check: Fuel and Horizon for all selected tugs
                all_feasible = True
                trans_back_lvls = []
                for i, st in enumerate(selected):
                    # Fuel to task
                    f_to = st['beta'] * st['hp'] * (st['dist_to'] / speed_vals[trans_to_lvls[i]]) * rho[trans_to_lvls[i]]
                    # Fuel for service
                    f_serv = st['alpha'] * st['hp'] * t_s * rho[s_speed]
                    # Return to depot: pick speed index 1, check if fuel and time allow
                    f_back = st['beta'] * st['hp'] * (st['dist_back'] / speed_vals[1]) * rho[1]
                    
                    if st['fuel_used'] + f_to + f_serv + f_back > st['f_cap']:
                        all_feasible = False; break
                    if start_time + t_s + (st['dist_back'] / speed_vals[1]) > problem_state['planning_horizon']:
                        all_feasible = False; break
                    trans_back_lvls.append(1)
                
                if all_feasible:
                    return AppendTaskOperator(
                        tugboat_ids=[st['id'] for st in selected],
                        task_id=task_id,
                        start_time=float(start_time),
                        service_speed=s_speed,
                        transit_speeds_to=trans_to_lvls,
                        transit_speeds_from=trans_back_lvls
                    ), algorithm_data

    return None, algorithm_data