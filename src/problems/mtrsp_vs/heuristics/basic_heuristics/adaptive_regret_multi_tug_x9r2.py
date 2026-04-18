from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_regret_multi_tug_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Regret Multi-Tug Insertion:
    1. Supports multi-tugboat assignment for high-HP tasks.
    2. Uses a normalized priority score combining regret, TW tightness, and HP demand.
    3. Evaluates all speed combinations to maximize slack while minimizing fuel.
    4. Dynamically handles the 'single-option' regret case.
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

    def evaluate_single_tug(task_id: int, tug_id: int, pos: int) -> Optional[dict]:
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
        # Explore speed levels for transit and service
        for l_to in range(3):
            arr_t = ready_t + (d_to / speed_vals[l_to])
            start_t = max(arr_t, tw_l)
            if start_t > tw_u: continue
            
            for l_serv in range(3):
                end_t = start_t + (d_serv / speed_vals[l_serv])
                if end_t > ps['planning_horizon']: continue
                
                # Check feasibility for next node
                l_from = 0
                if to_node <= num_tasks:
                    next_start = sol.task_start_times[to_node]
                    if end_t + (d_from / speed_vals[2]) > next_start: continue
                    for lf in range(3):
                        if end_t + (d_from / speed_vals[lf]) <= next_start:
                            l_from = lf
                            break
                
                # Fuel calculation
                f_to = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_from * (speed_vals[l_from]**2 / 1000.0)
                
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    old_l = sol.transit_speeds.get((tug_id, from_node, to_node), 1)
                    f_old = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                
                added_fuel = f_to + f_serv + f_from - f_old
                # Slack encourages earlier completion to keep options open
                slack_bonus = (tw_u - start_t) * 2.0 
                score = added_fuel - slack_bonus

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {
                        'score': score, 'fuel': added_fuel, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t
                    }
        return best_cfg

    task_candidates = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        options = []
        
        # Check single-tugboat possibilities
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_single_tug(t_id, k, p)
                    if res:
                        options.append({'cost': res['fuel'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # Check multi-tugboat possibilities if needed/allowed
        if not options and ps['task_max_tugs'][t_id-1] > 1:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        # For multi-tug, simplify: try appending to both
                        res1 = evaluate_single_tug(t_id, k1, len(sol.routes[k1]))
                        res2 = evaluate_single_tug(t_id, k2, len(sol.routes[k2]))
                        if res1 and res2:
                            # Synchronize start time
                            sync_start = max(res1['start_t'], res2['start_t'])
                            if sync_start <= ps['task_time_window_upper'][t_id-1]:
                                combined_fuel = res1['fuel'] + res2['fuel']
                                options.append({
                                    'cost': combined_fuel, 'tugs': [k1, k2], 'pos': [len(sol.routes[k1]), len(sol.routes[k2])],
                                    'res': {**res1, 'start_t': sync_start}
                                })

        if not options: continue
        options.sort(key=lambda x: x['cost'])
        
        best = options[0]
        # Robust Regret: if only one option, regret is based on task cost relative to average
        if len(options) > 1:
            regret = options[1]['cost'] - best['cost']
        else:
            regret = abs(best['cost']) * 0.5 + 100.0
            
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        # Normalized Priority: Regret + Time Window Tightness + HP Demand
        priority = (regret / 500.0) + (10.0 / (tw_width + 0.5)) + (min_hp / 5000.0)
        
        task_candidates.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_candidates:
        return None, {}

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