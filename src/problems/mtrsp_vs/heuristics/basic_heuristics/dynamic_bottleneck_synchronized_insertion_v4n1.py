from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def dynamic_bottleneck_synchronized_insertion_v4n1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Dynamic Bottleneck Synchronized Insertion (DBSI):
    1. Identifies bottleneck tasks based on HP-Time pressure.
    2. Synchronizes a team of tugboats by calculating the earliest feasible 'team arrival'.
    3. Adaptive speed selection: starts slow and increases speed only to meet deadlines.
    4. Evaluates insertion cost as the net change in fuel across the whole route segment.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    
    unsolved = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

    def get_arrival_info(tug_id: int, pos: int) -> tuple[int, float, float]:
        route = sol.routes[tug_id]
        if pos == 0:
            return 0, 0.0, 0.0 # node, ready_time, fuel_spent_so_far
        
        curr_node = 0
        curr_t = 0.0
        curr_f = 0.0
        for i in range(pos):
            next_node = route[i]
            d_to = get_dist(curr_node, next_node)
            l_to = sol.transit_speeds.get((tug_id, curr_node, next_node), 1)
            l_serv = sol.task_service_speeds[next_node]
            d_serv = ps['task_service_distance'][next_node-1]
            
            # Transit
            curr_t += d_to / speed_vals[l_to]
            curr_t = max(curr_t, ps['task_time_window_lower'][next_node-1])
            curr_f += ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_to * (speed_vals[l_to]**2 / 1000.0)
            
            # Service
            curr_t += d_serv / speed_vals[l_serv]
            curr_f += ps['tugboat_alpha'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
            curr_node = next_node
            
        return curr_node, curr_t, curr_f

    task_priorities = []
    for t_id in unsolved:
        hp_req = ps['task_min_horsepower'][t_id - 1]
        tw_width = max(0.1, ps['task_time_window_upper'][t_id - 1] - ps['task_time_window_lower'][t_id - 1])
        # Pressure: High HP and Tight TW = High Priority
        pressure = hp_req / tw_width
        task_priorities.append((t_id, pressure))
    
    # Sort tasks by bottleneck pressure
    task_priorities.sort(key=lambda x: x[1], reverse=True)

    for t_id, _ in task_priorities:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]

        tug_options = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            fuel_cap = ps['tugboat_fuel_capacity'][k]
            
            for p in range(len(sol.routes[k]) + 1):
                prev_node, ready_t, fuel_spent = get_arrival_info(k, p)
                next_node = sol.routes[k][p] if p < len(sol.routes[k]) else num_tasks + 1
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                
                # Find most efficient speed combo that works
                best_k_cost = float('inf')
                best_k_cfg = None
                
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    for l_serv in range(3):
                        start_t = max(arr_t, tw_l)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t > ps['planning_horizon']: continue
                        
                        # Check if we can reach the next node in time
                        l_from = 0
                        if next_node <= num_tasks:
                            req_next_t = sol.task_start_times[next_node]
                            possible = False
                            for lf in range(3):
                                if end_t + (get_dist(t_id, next_node) / speed_vals[lf]) <= req_next_t:
                                    l_from = lf
                                    possible = True
                                    break
                            if not possible: continue
                        
                        f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                        
                        # Subtract cost of removed arc
                        f_removed = 0
                        if p < len(sol.routes[k]) or (p == 0 and len(sol.routes[k]) > 0):
                            l_old = sol.transit_speeds.get((k, prev_node, next_node), 1)
                            f_removed = ps['tugboat_beta'][k] * hp_k * get_dist(prev_node, next_node) * (speed_vals[l_old]**2 / 1000.0)
                        
                        net_fuel = f_to + f_serv + f_from - f_removed
                        if fuel_spent + f_to + f_serv + f_from <= fuel_cap:
                            if net_fuel < best_k_cost:
                                best_k_cost = net_fuel
                                best_k_cfg = {
                                    'k': k, 'p': p, 'l_to': l_to, 'l_serv': l_serv, 
                                    'l_from': l_from, 'start_t': start_t, 'cost': net_fuel
                                }
                
                if best_k_cfg:
                    tug_options.append(best_k_cfg)

        if not tug_options:
            continue

        # Team Selection: Sort by efficiency (cost per HP provided)
        tug_options.sort(key=lambda x: x['cost'] / ps['tugboat_horsepower'][x['k']])
        
        team = []
        current_hp = 0.0
        for opt in tug_options:
            if opt['k'] not in [m['k'] for m in team]:
                team.append(opt)
                current_hp += ps['tugboat_horsepower'][opt['k']]
                if current_hp >= min_hp:
                    break
            if len(team) >= max_tugs_allowed:
                break
        
        if current_hp >= min_hp:
            # Synchronize start time (all tugs must be there)
            sync_start_t = max(m['start_t'] for m in team)
            if sync_start_t <= tw_u:
                # Synchronize service speed (conservative: use highest fuel efficiency among required)
                sync_l_serv = team[0]['l_serv'] 
                
                op = InsertTaskOperator(
                    tugboat_ids=[m['k'] for m in team],
                    task_id=t_id,
                    positions=[m['p'] for m in team],
                    start_time=sync_start_t,
                    service_speed=sync_l_serv,
                    transit_speeds_to=[m['l_to'] for m in team],
                    transit_speeds_from=[m['l_from'] for m in team]
                )
                
                try:
                    if validate(op.run(sol)):
                        return op, {}
                except:
                    continue

    return None, {}