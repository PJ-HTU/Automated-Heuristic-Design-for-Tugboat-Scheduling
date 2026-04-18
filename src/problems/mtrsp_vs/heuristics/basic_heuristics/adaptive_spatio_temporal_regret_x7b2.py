from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_spatio_temporal_regret_x7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Spatio-Temporal Regret (ASTR):
    1. Computes Spatio-Temporal Density to prioritize tasks in 'crowded' regions.
    2. Explores synchronized multi-tug insertions across all route positions.
    3. Balances fuel efficiency with time-window preservation using a Pareto-inspired score.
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

    # 1. Spatio-Temporal Density Analysis
    task_density = {}
    for t1 in unsolved:
        density = 0
        t1_l, t1_u = ps['task_time_window_lower'][t1-1], ps['task_time_window_upper'][t1-1]
        for t2 in unsolved:
            if t1 == t2: continue
            dist = get_dist(t1, t2)
            time_overlap = max(0, min(t1_u, ps['task_time_window_upper'][t2-1]) - max(t1_l, ps['task_time_window_lower'][t2-1]))
            # High density if tasks are close in space and time
            density += (time_overlap + 1.0) / (dist / speed_vals[1] + 1.0)
        task_density[t1] = density

    def evaluate_insertion(task_id: int, tug_id: int, pos: int, min_start: float = 0.0) -> Optional[dict]:
        route = sol.routes[tug_id]
        from_node = route[pos-1] if pos > 0 else 0
        to_node = route[pos] if pos < len(route) else num_tasks + 1
        
        # Calculate earliest ready time for tugboat at this position
        if pos == 0:
            ready_t = 0.0
        else:
            prev = route[pos-1]
            ready_t = sol.task_start_times[prev] + (ps['task_service_distance'][prev-1] / speed_vals[sol.task_service_speeds[prev]])
        
        ready_t = max(ready_t, min_start)
        d_to = get_dist(from_node, task_id)
        d_serv = ps['task_service_distance'][task_id - 1]
        d_from = get_dist(task_id, to_node)
        tw_l, tw_u = ps['task_time_window_lower'][task_id-1], ps['task_time_window_upper'][task_id-1]
        
        best_cfg = None
        for l_to in range(3):
            arr_t = ready_t + (d_to / speed_vals[l_to])
            start_t = max(arr_t, tw_l)
            if start_t > tw_u: continue
            
            for l_serv in range(3):
                end_t = start_t + (d_serv / speed_vals[l_serv])
                if end_t > ps['planning_horizon']: continue
                
                # Feasibility check for the following node
                l_from = -1
                for lf in range(3):
                    arr_next = end_t + (d_from / speed_vals[lf])
                    limit = ps['planning_horizon'] if to_node > num_tasks else sol.task_start_times[to_node]
                    if arr_next <= limit:
                        l_from = lf
                        break
                if l_from == -1: continue

                # Efficiency calculation
                hp = ps['tugboat_horsepower'][tug_id]
                f_to = ps['tugboat_beta'][tug_id] * hp * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * hp * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * hp * d_from * (speed_vals[l_from]**2 / 1000.0)
                
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    f_old = ps['tugboat_beta'][tug_id] * hp * get_dist(from_node, to_node) * (speed_vals[1]**2 / 1000.0)
                
                net_fuel = f_to + f_serv + f_from - f_old
                # Delay penalty: consuming time window is "expensive"
                time_cost = (start_t - tw_l) * (net_fuel * 0.1 + 5.0)
                score = net_fuel + time_cost

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {'score': score, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t}
        return best_cfg

    task_options = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        valid_configs = []
        
        # Single Tug Search
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_insertion(t_id, k, p)
                    if res:
                        valid_configs.append({'cost': res['score'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # Multi-Tug Search (Synchronized)
        if ps['task_max_tugs'][t_id-1] >= 2:
            # Heuristic: try pairs of tugs that are relatively free
            potential_tugs = sorted(range(num_tugs), key=lambda x: len(sol.routes[x]))[:8]
            for idx, k1 in enumerate(potential_tugs):
                for k2 in potential_tugs[idx+1:]:
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        # Find best mutual start time
                        res1 = evaluate_insertion(t_id, k1, len(sol.routes[k1]))
                        res2 = evaluate_insertion(t_id, k2, len(sol.routes[k2]))
                        if res1 and res2:
                            sync_t = max(res1['start_t'], res2['start_t'])
                            if sync_t <= ps['task_time_window_upper'][t_id-1]:
                                # Re-evaluate with synced time
                                r1 = evaluate_insertion(t_id, k1, len(sol.routes[k1]), min_start=sync_t)
                                r2 = evaluate_insertion(t_id, k2, len(sol.routes[k2]), min_start=sync_t)
                                if r1 and r2:
                                    valid_configs.append({
                                        'cost': (r1['score'] + r2['score']) * 1.15,
                                        'tugs': [k1, k2], 'pos': [len(sol.routes[k1]), len(sol.routes[k2])],
                                        'res': {**r1, 'start_t': max(r1['start_t'], r2['start_t'])}
                                    })

        if not valid_configs: continue
        valid_configs.sort(key=lambda x: x['cost'])
        
        # Calculate Regret weighted by Spatio-Temporal Density
        best = valid_configs[0]
        regret = (valid_configs[1]['cost'] - best['cost']) if len(valid_configs) > 1 else 50.0
        priority = regret * (1.0 + 0.1 * task_density[t_id])
        task_options.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_options:
        return None, {}

    # Sort by priority (highest regret first)
    task_options.sort(key=lambda x: x['priority'], reverse=True)

    for task_info in task_options:
        b = task_info['best']
        res = b['res']
        op = InsertTaskOperator(
            tugboat_ids=b['tugs'],
            task_id=task_info['t_id'],
            positions=b['pos'],
            start_time=res['start_t'],
            service_speed=res['l_serv'],
            transit_speeds_to=res['l_to'],
            transit_speeds_from=res['l_from']
        )
        if validate(op.run(sol)):
            return op, {}

    return None, {}