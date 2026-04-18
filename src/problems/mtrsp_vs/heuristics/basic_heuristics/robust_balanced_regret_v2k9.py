from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_balanced_regret_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved Adaptive Regret Heuristic:
    1. Dynamic normalization of regret scores to handle varying instance scales.
    2. Enhanced multi-tug synchronization logic for insertions.
    3. Balanced priority score incorporating TW urgency, HP demand, and relative regret.
    4. Improved fuel-slack tradeoff using a dimensionless ratio.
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

    def get_ready_time(tug_id: int, pos: int, route: List[int]) -> float:
        if pos == 0: return 0.0
        prev_task = route[pos-1]
        start_t = sol.task_start_times[prev_task]
        v_s = speed_vals[sol.task_service_speeds[prev_task]]
        d_s = ps['task_service_distance'][prev_task-1]
        return start_t + (d_s / v_s)

    def evaluate_tug_insertion(task_id: int, tug_id: int, pos: int) -> Optional[dict]:
        route = sol.routes[tug_id]
        from_node = route[pos-1] if pos > 0 else 0
        to_node = route[pos] if pos < len(route) else num_tasks + 1
        
        ready_t = get_ready_time(tug_id, pos, route)
        d_to = get_dist(from_node, task_id)
        d_serv = ps['task_service_distance'][task_id - 1]
        d_from = get_dist(task_id, to_node)
        
        tw_l = ps['task_time_window_lower'][task_id - 1]
        tw_u = ps['task_time_window_upper'][task_id - 1]
        
        best_cfg = None
        # Optimization: prioritize l_serv = 1 (medium) then 0, then 2 for balance
        for l_serv in [1, 0, 2]:
            t_serv = d_serv / speed_vals[l_serv]
            # Pruning based on planning horizon
            if tw_l + t_serv > ps['planning_horizon']: continue
            
            for l_to in range(3):
                arr_t = ready_t + (d_to / speed_vals[l_to])
                start_t = max(arr_t, tw_l)
                if start_t > tw_u: continue
                
                end_t = start_t + t_serv
                if end_t > ps['planning_horizon']: continue
                
                # Check feasibility for next node
                l_from = -1
                if to_node <= num_tasks:
                    next_start = sol.task_start_times[to_node]
                    # Must be able to reach next task by its fixed start time
                    for lf in [0, 1, 2]:
                        if end_t + (d_from / speed_vals[lf]) <= next_start:
                            l_from = lf
                            break
                    if l_from == -1: continue
                else:
                    l_from = 0 # Default to slow for depot return

                # Fuel calculation
                f_to = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_from * (speed_vals[l_from]**2 / 1000.0)
                
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    old_l = sol.transit_speeds.get((tug_id, from_node, to_node), 1)
                    f_old = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                
                added_fuel = f_to + f_serv + f_from - f_old
                # Slack: earlier is better, but penalized less than fuel
                slack = tw_u - start_t
                score = added_fuel - (slack * 5.0)

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {
                        'score': score, 'fuel': added_fuel, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t
                    }
        return best_cfg

    task_options_map = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        options = []
        
        # 1. Evaluate single tug insertions
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_tug_insertion(t_id, k, p)
                    if res:
                        options.append({'cost': res['fuel'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # 2. Evaluate multi-tug (limited to 2 for performance, if single not enough or allowed)
        if (not options or min_hp > 5000) and max_tugs_allowed >= 2:
            # Sort tugs by proximity to task to reduce search space
            tug_dists = []
            for k in range(num_tugs):
                curr_node = sol.routes[k][-1] if sol.routes[k] else 0
                tug_dists.append((k, get_dist(curr_node, t_id)))
            tug_dists.sort(key=lambda x: x[1])
            
            top_tugs = [x[0] for x in tug_dists[:5]] # Check top 5 closest tugs
            for i, k1 in enumerate(top_tugs):
                for k2 in top_tugs[i+1:]:
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        res1 = evaluate_tug_insertion(t_id, k1, len(sol.routes[k1]))
                        res2 = evaluate_tug_insertion(t_id, k2, len(sol.routes[k2]))
                        if res1 and res2:
                            sync_start = max(res1['start_t'], res2['start_t'])
                            if sync_start <= ps['task_time_window_upper'][t_id-1]:
                                options.append({
                                    'cost': res1['fuel'] + res2['fuel'],
                                    'tugs': [k1, k2],
                                    'pos': [len(sol.routes[k1]), len(sol.routes[k2])],
                                    'res': {**res1, 'start_t': sync_start}
                                })

        if options:
            options.sort(key=lambda x: x['cost'])
            task_options_map.append({'t_id': t_id, 'options': options})

    if not task_options_map:
        return None, {}

    # Calculate Regret with dynamic normalization
    max_regret = 1.0
    for item in task_options_map:
        opts = item['options']
        best_cost = opts[0]['cost']
        regret = opts[1]['cost'] - best_cost if len(opts) > 1 else best_cost * 0.2 + 50.0
        item['regret_val'] = regret
        max_regret = max(max_regret, regret)

    # Final Priority calculation
    for item in task_options_map:
        t_idx = item['t_id'] - 1
        tw_width = ps['task_time_window_upper'][t_idx] - ps['task_time_window_lower'][t_idx]
        urgency = (ps['planning_horizon'] - ps['task_time_window_lower'][t_idx]) / ps['planning_horizon']
        hp_demand = ps['task_min_horsepower'][t_idx] / max(ps['tugboat_horsepower'])
        
        # Priority = Normalized Regret + Tightness + HP Demand + Urgency
        item['priority'] = (item['regret_val'] / max_regret) + (5.0 / (tw_width + 1.0)) + hp_demand + urgency

    task_options_map.sort(key=lambda x: x['priority'], reverse=True)

    for cand in task_options_map:
        best = cand['options'][0]
        res = best['res']
        op = InsertTaskOperator(
            tugboat_ids=best['tugs'],
            task_id=cand['t_id'],
            positions=best['pos'],
            start_time=res['start_t'],
            service_speed=res['l_serv'],
            transit_speeds_to=res['l_to'],
            transit_speeds_from=res['l_from']
        )
        if validate(op.run(sol)):
            return op, {}

    return None, {}