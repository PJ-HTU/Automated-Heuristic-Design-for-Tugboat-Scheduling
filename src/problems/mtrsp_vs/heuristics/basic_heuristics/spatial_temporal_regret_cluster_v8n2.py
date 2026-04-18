from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_regret_cluster_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Regret Cluster Heuristic:
    1. Evaluates tasks based on a composite urgency score (TW tightness + HP demand).
    2. For each task, finds the best insertion point across all tugboats using an HP-efficient matching logic.
    3. Uses a 'look-ahead' cost that accounts for the fuel increase and the loss of temporal slack.
    4. Supports multi-tug synchronization for high-demand tasks.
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

    def get_task_finish_time(t_id: int) -> float:
        start_t = sol.task_start_times[t_id]
        l_serv = sol.task_service_speeds[t_id]
        return start_t + (ps['task_service_distance'][t_id-1] / speed_vals[l_serv])

    def evaluate_insertion(task_id: int, tug_id: int, pos: int) -> Optional[dict]:
        route = sol.routes[tug_id]
        from_node = route[pos-1] if pos > 0 else 0
        to_node = route[pos] if pos < len(route) else num_tasks + 1
        
        # Earliest time tug is available at from_node
        ready_t = 0.0
        if pos > 0:
            ready_t = get_task_finish_time(from_node)
            
        d_to = get_dist(from_node, task_id)
        d_serv = ps['task_service_distance'][task_id - 1]
        d_from = get_dist(task_id, to_node)
        
        tw_l = ps['task_time_window_lower'][task_id - 1]
        tw_u = ps['task_time_window_upper'][task_id - 1]
        
        best_cfg = None
        # Speed level optimization
        for l_to in range(3):
            arr_t = ready_t + (d_to / speed_vals[l_to])
            start_t = max(arr_t, tw_l)
            if start_t > tw_u: continue
            
            for l_serv in range(3):
                end_t = start_t + (d_serv / speed_vals[l_serv])
                if end_t > ps['planning_horizon']: continue
                
                # Check feasibility for downstream node
                found_lf = False
                best_lf = 0
                if to_node <= num_tasks:
                    next_start = sol.task_start_times[to_node]
                    for lf in [2, 1, 0]: # Try to be fast if needed, but prefer slow
                        if end_t + (d_from / speed_vals[lf]) <= next_start:
                            best_lf = lf
                            found_lf = True
                else:
                    found_lf = True # Returning to depot
                    best_lf = 0 # Fuel efficient return
                
                if not found_lf: continue

                # Calculate Fuel
                hp = ps['tugboat_horsepower'][tug_id]
                f_to = ps['tugboat_beta'][tug_id] * hp * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * hp * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * hp * d_from * (speed_vals[best_lf]**2 / 1000.0)
                
                # Subtract old arc fuel
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    old_l = sol.transit_speeds.get((tug_id, from_node, to_node), 1)
                    f_old = ps['tugboat_beta'][tug_id] * hp * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                
                added_fuel = f_to + f_serv + f_from - f_old
                # Penalty for using up time window (slack)
                slack_loss = (start_t - tw_l) * 5.0
                score = added_fuel + slack_loss

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {
                        'score': score, 'fuel': added_fuel, 'l_to': l_to, 'l_serv': l_serv, 'l_from': best_lf, 'start_t': start_t
                    }
        return best_cfg

    task_rankings = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        
        # Collect all possible single-tug and multi-tug options
        options = []
        
        # 1-Tug Options
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_insertion(t_id, k, p)
                    if res:
                        options.append({'cost': res['score'], 'tugs': [k], 'pos': [p], 'res': res, 'hp_waste': ps['tugboat_horsepower'][k] - min_hp})
        
        # 2-Tug Options (only if needed or beneficial)
        if max_tugs_allowed >= 2:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        # For multi-tug, simplify to append-only to control complexity
                        res1 = evaluate_insertion(t_id, k1, len(sol.routes[k1]))
                        res2 = evaluate_insertion(t_id, k2, len(sol.routes[k2]))
                        if res1 and res2:
                            sync_start = max(res1['start_t'], res2['start_t'])
                            if sync_start <= ps['task_time_window_upper'][t_id-1]:
                                total_score = res1['score'] + res2['score']
                                hp_waste = (ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2]) - min_hp
                                options.append({
                                    'cost': total_score, 'tugs': [k1, k2], 'pos': [len(sol.routes[k1]), len(sol.routes[k2])],
                                    'res': {**res1, 'start_t': sync_start}, 'hp_waste': hp_waste
                                })

        if not options: continue
        
        # Sort by cost and HP efficiency
        options.sort(key=lambda x: (x['cost'], x['hp_waste']))
        
        # Regret Calculation
        best = options[0]
        regret = options[1]['cost'] - best['cost'] if len(options) > 1 else 200.0
        
        # Priority: Regret + Urgency (TW) + HP Difficulty
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        priority = regret + (50.0 / (tw_width + 1.0)) + (min_hp / 100.0)
        
        task_rankings.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_rankings:
        return None, {}

    # Sort tasks by priority descending
    task_rankings.sort(key=lambda x: x['priority'], reverse=True)

    for rank in task_rankings:
        b = rank['best']
        res = b['res']
        op = InsertTaskOperator(
            tugboat_ids=b['tugs'],
            task_id=rank['t_id'],
            positions=b['pos'],
            start_time=res['start_t'],
            service_speed=res['l_serv'],
            transit_speeds_to=res['l_to'],
            transit_speeds_from=res['l_from']
        )
        if validate(op.run(sol)):
            return op, {}

    return None, {}