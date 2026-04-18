from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union
import math

def spatial_temporal_bottleneck_aware_insertion_k8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Bottleneck Aware (STBA) Heuristic:
    1. Identifies tasks in high-contention regions (spatial-temporal clusters).
    2. Calculates a 'Bottleneck Index' using TW overlap and HP demand.
    3. Uses a multi-objective insertion cost: Fuel + (1 - normalized_slack) * alpha.
    4. Implements a 'Look-ahead' for depot return to ensure fuel feasibility.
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

    # 1. Calculate Bottleneck Index for unsolved tasks
    bottleneck_scores = {}
    for t_id in unsolved:
        idx = t_id - 1
        overlap_count = 0
        for other_id in unsolved:
            if t_id == other_id: continue
            oidx = other_id - 1
            # Check for Time Window Overlap
            if not (ps['task_time_window_upper'][idx] < ps['task_time_window_lower'][oidx] or 
                    ps['task_time_window_lower'][idx] > ps['task_time_window_upper'][oidx]):
                overlap_count += 1
        
        # Bottleneck = (Overlap Count * HP Demand) / TW Width
        tw_width = max(0.5, ps['task_time_window_upper'][idx] - ps['task_time_window_lower'][idx])
        hp_demand = ps['task_min_horsepower'][idx]
        bottleneck_scores[t_id] = (overlap_count + 1) * hp_demand / tw_width

    def evaluate_insertion(task_id: int, tug_id: int, pos: int) -> Optional[dict]:
        route = sol.routes[tug_id]
        from_node = route[pos-1] if pos > 0 else 0
        to_node = route[pos] if pos < len(route) else num_tasks + 1
        
        # Determine ready time
        if pos == 0:
            ready_t = 0.0
        else:
            prev = route[pos-1]
            ready_t = sol.task_start_times[prev] + (ps['task_service_distance'][prev-1] / speed_vals[sol.task_service_speeds[prev]])

        d_to = get_dist(from_node, task_id)
        d_serv = ps['task_service_distance'][task_id - 1]
        d_from = get_dist(task_id, to_node)
        tw_l, tw_u = ps['task_time_window_lower'][task_id-1], ps['task_time_window_upper'][task_id-1]
        
        hp_k = ps['tugboat_horsepower'][tug_id]
        best_cfg = None

        # Speed level 1 (Medium) is the baseline for fuel/time balance
        for l_serv in [1, 0, 2]:
            t_serv = d_serv / speed_vals[l_serv]
            for l_to in [1, 2, 0]: # Prefer faster to reach earlier if needed
                arr_t = ready_t + (d_to / speed_vals[l_to])
                start_t = max(arr_t, tw_l)
                if start_t > tw_u: continue
                
                end_t = start_t + t_serv
                if end_t > ps['planning_horizon']: continue
                
                # Forward feasibility
                l_from = -1
                if to_node <= num_tasks:
                    target_t = sol.task_start_times[to_node]
                    for lf in [1, 2, 0]:
                        if end_t + (d_from / speed_vals[lf]) <= target_t:
                            l_from = lf; break
                else:
                    # Returning to depot: check if possible within horizon
                    for lf in [0, 1, 2]:
                        if end_t + (d_from / speed_vals[lf]) <= ps['planning_horizon']:
                            l_from = lf; break
                
                if l_from == -1: continue

                # Calculate Fuel
                f_to = ps['tugboat_beta'][tug_id] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                
                # Subtract removed arc fuel
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    old_l = sol.transit_speeds.get((tug_id, from_node, to_node), 1)
                    f_old = ps['tugboat_beta'][tug_id] * hp_k * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                
                added_fuel = f_to + f_serv + f_from - f_old
                # Penalty for using time (normalized by horizon)
                time_cost = (end_t / ps['planning_horizon']) * 50.0 
                score = added_fuel + time_cost

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {'score': score, 'fuel': added_fuel, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t}
        
        return best_cfg

    task_candidates = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        options = []
        
        # Single tug search
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_insertion(t_id, k, p)
                    if res:
                        options.append({'cost': res['score'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # Multi-tug search for high-demand or otherwise impossible tasks
        if (not options or min_hp > 4000) and ps['task_max_tugs'][t_id-1] >= 2:
            # Heuristic: only try to append for multi-tug to save complexity
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        r1 = evaluate_insertion(t_id, k1, len(sol.routes[k1]))
                        r2 = evaluate_insertion(t_id, k2, len(sol.routes[k2]))
                        if r1 and r2:
                            sync_t = max(r1['start_t'], r2['start_t'])
                            if sync_t <= ps['task_time_window_upper'][t_id-1]:
                                options.append({
                                    'cost': (r1['score'] + r2['score']) * 1.1, # Coordination tax
                                    'tugs': [k1, k2], 'pos': [len(sol.routes[k1]), len(sol.routes[k2])],
                                    'res': {**r1, 'start_t': sync_t}
                                })

        if options:
            options.sort(key=lambda x: x['cost'])
            # Priority = Bottleneck Index / Best Cost
            priority = bottleneck_scores[t_id] / (options[0]['cost'] + 1.0)
            task_candidates.append({'t_id': t_id, 'priority': priority, 'best': options[0]})

    # Sort by priority descending
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)

    for cand in task_candidates:
        b = cand['best']
        res = b['res']
        op = InsertTaskOperator(
            tugboat_ids=b['tugs'],
            task_id=cand['t_id'],
            positions=b['pos'],
            start_time=res['start_t'],
            service_speed=res['l_serv'],
            transit_speeds_to=res['l_to'],
            transit_speeds_from=res['l_from']
        )
        if validate(op.run(sol)):
            return op, {}

    return None, {}