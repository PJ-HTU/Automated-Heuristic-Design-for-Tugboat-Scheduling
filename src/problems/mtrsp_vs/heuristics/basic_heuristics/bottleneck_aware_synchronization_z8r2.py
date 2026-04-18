from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def bottleneck_aware_synchronization_z8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Bottleneck-Aware Synchronization (BAS):
    1. Identifies bottleneck tasks based on HP demand and TW tightness.
    2. For each task, finds optimal insertion points for all tugboats.
    3. Forms a synchronized team by minimizing the marginal fuel increase.
    4. Adaptively adjusts speeds to satisfy arrival synchronization.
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

    def get_route_timing(k: int):
        """Returns a list of (node, end_time, fuel_at_node) for a route."""
        route = sol.routes[k]
        timings = [(0, 0.0, 0.0)] # (node, end_time, fuel)
        curr_f = 0.0
        prev_node = 0
        for t_idx in route:
            d_to = get_dist(prev_node, t_idx)
            l_to = sol.transit_speeds.get((k, prev_node, t_idx), 1)
            f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
            
            start_t = sol.task_start_times[t_idx]
            l_serv = sol.task_service_speeds[t_idx]
            d_serv = ps['task_service_distance'][t_idx-1]
            f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
            
            curr_f += (f_to + f_serv)
            end_t = start_t + (d_serv / speed_vals[l_serv])
            timings.append((t_idx, end_t, curr_f))
            prev_node = t_idx
        return timings

    # 1. Evaluate Task Bottleneck Scores
    task_priorities = []
    for t_id in unsolved:
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        hp_req = ps['task_min_horsepower'][t_id-1]
        # Priority = HP demand / (Time Window Width + epsilon)
        priority = hp_req / (tw_width + 0.5)
        task_priorities.append((t_id, priority))
    
    task_priorities.sort(key=lambda x: x[1], reverse=True)

    # 2. Iterate through tasks by bottleneck priority
    for t_id, _ in task_priorities:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]

        tug_insertion_options = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            route_timings = get_route_timing(k)
            
            for p in range(len(sol.routes[k]) + 1):
                prev_node, ready_t, fuel_so_far = route_timings[p]
                next_node = sol.routes[k][p] if p < len(sol.routes[k]) else num_tasks + 1
                
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                d_old = get_dist(prev_node, next_node) if (p < len(sol.routes[k]) or (p == 0 and len(sol.routes[k]) > 0)) else 0

                # Find best speeds for this specific insertion point
                best_p_cost = float('inf')
                best_p_cfg = None

                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    for l_serv in range(2): # Prefer efficient service
                        start_t = max(arr_t, tw_l)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t > ps['planning_horizon']: continue
                        
                        # Check feasibility for next node
                        l_from = 0
                        feasible_p = True
                        if next_node <= num_tasks:
                            next_start = sol.task_start_times[next_node]
                            if end_t + (d_from / speed_vals[2]) > next_start:
                                feasible_p = False
                            else:
                                for lf in range(3):
                                    if end_t + (d_from / speed_vals[lf]) <= next_start:
                                        l_from = lf; break
                        
                        if not feasible_p: continue

                        f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                        
                        # Subtract old transit fuel
                        old_l = sol.transit_speeds.get((k, prev_node, next_node), 1)
                        f_old = ps['tugboat_beta'][k] * hp_k * d_old * (speed_vals[old_l]**2 / 1000.0)
                        
                        marginal_fuel = f_to + f_serv + f_from - f_old
                        if fuel_so_far + marginal_fuel > ps['tugboat_fuel_capacity'][k]: continue

                        if marginal_fuel < best_p_cost:
                            best_p_cost = marginal_fuel
                            best_p_cfg = {
                                'k': k, 'p': p, 'cost': marginal_fuel, 
                                'start_t': start_t, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from
                            }
                
                if best_p_cfg:
                    tug_insertion_options.append(best_p_cfg)

        # 3. Team Formation (Greedy by Marginal Cost efficiency)
        tug_insertion_options.sort(key=lambda x: x['cost'] / ps['tugboat_horsepower'][x['k']])
        
        selected_team = []
        current_hp = 0.0
        for opt in tug_insertion_options:
            if opt['k'] in [s['k'] for s in selected_team]: continue
            selected_team.append(opt)
            current_hp += ps['tugboat_horsepower'][opt['k']]
            if current_hp >= min_hp: break
            if len(selected_team) >= max_tugs_allowed: break
        
        if current_hp >= min_hp:
            # Synchronize start time (max of all team arrivals)
            synced_start_t = max(s['start_t'] for s in selected_team)
            if synced_start_t <= tw_u:
                # Synchronize service speed (slowest chosen by team for fuel)
                synced_l_serv = max(s['l_serv'] for s in selected_team)
                
                op = InsertTaskOperator(
                    tugboat_ids=[s['k'] for s in selected_team],
                    task_id=t_id,
                    positions=[s['p'] for s in selected_team],
                    start_time=synced_start_t,
                    service_speed=synced_l_serv,
                    transit_speeds_to=[s['l_to'] for s in selected_team],
                    transit_speeds_from=[s['l_from'] for s in selected_team]
                )
                
                try:
                    if validate(op.run(sol)):
                        return op, {}
                except:
                    continue

    return None, {}