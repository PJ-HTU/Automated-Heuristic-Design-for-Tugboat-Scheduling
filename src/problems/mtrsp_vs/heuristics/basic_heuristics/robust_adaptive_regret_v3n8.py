from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_adaptive_regret_v3n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Robust Adaptive Regret Insertion (v3n8):
    - Dynamically normalizes regret based on task-specific cost scales.
    - Enhances multi-tugboat search by exploring insertion points.
    - Integrates fuel capacity checks directly into the evaluation.
    - Balances fuel costs with a time-horizon aware slack bonus.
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
        return dist_mat.get(key, 0.0)

    def get_ready_time(tug_id: int, pos: int, route: List[int]) -> float:
        if pos == 0: return 0.0
        prev_task = route[pos-1]
        start_t = sol.task_start_times[prev_task]
        v_s = speed_vals[sol.task_service_speeds[prev_task]]
        d_s = ps['task_service_distance'][prev_task-1]
        return start_t + (d_s / v_s)

    def calculate_route_fuel(tug_id: int, route: List[int]) -> float:
        fuel = 0.0
        curr = 0
        for task in route:
            # Transit to task
            d_to = get_dist(curr, task)
            l_to = sol.transit_speeds.get((tug_id, curr, task), 1)
            fuel += ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_to * (speed_vals[l_to]**2 / 1000.0)
            # Service
            d_serv = ps['task_service_distance'][task-1]
            l_serv = sol.task_service_speeds[task]
            fuel += ps['tugboat_alpha'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
            curr = task
        # Transit to depot
        d_end = get_dist(curr, num_tasks + 1)
        l_end = sol.transit_speeds.get((tug_id, curr, num_tasks + 1), 1)
        fuel += ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_end * (speed_vals[l_end]**2 / 1000.0)
        return fuel

    tug_fuel_used = [calculate_route_fuel(k, sol.routes[k]) for k in range(num_tugs)]

    def evaluate_insertion(task_id: int, tug_id: int, pos: int) -> Optional[dict]:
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
        for l_to in [2, 1, 0]: # Try fast transit first to check feasibility
            arr_t = ready_t + (d_to / speed_vals[l_to])
            start_t = max(arr_t, tw_l)
            if start_t > tw_u: continue
            
            for l_serv in range(3):
                end_t = start_t + (d_serv / speed_vals[l_serv])
                if end_t > ps['planning_horizon']: continue
                
                l_from = 0
                if to_node <= num_tasks:
                    next_start = sol.task_start_times[to_node]
                    if end_t + (d_from / speed_vals[2]) > next_start: continue
                    for lf in range(3):
                        if end_t + (d_from / speed_vals[lf]) <= next_start:
                            l_from = lf
                            break
                else:
                    l_from = 1 # Default transit to depot

                f_to = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_from * (speed_vals[l_from]**2 / 1000.0)
                
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    old_l = sol.transit_speeds.get((tug_id, from_node, to_node), 1)
                    f_old = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                
                added_fuel = f_to + f_serv + f_from - f_old
                if tug_fuel_used[tug_id] + added_fuel > ps['tugboat_fuel_capacity'][tug_id]: continue

                slack_bonus = (tw_u - start_t) * 1.5 + (ps['planning_horizon'] - end_t) * 0.5
                score = added_fuel - slack_bonus

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {'score': score, 'fuel': added_fuel, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t}
        return best_cfg

    task_candidates = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        options = []
        
        # 1. Single-tugboat options
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_insertion(t_id, k, p)
                    if res:
                        options.append({'cost': res['fuel'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # 2. Multi-tugboat options (if needed)
        if (not options or min_hp > ps['avg_task_hp_demand']) and ps['task_max_tugs'][t_id-1] > 1:
            # Simplified search: consider pairs of tugboats at their best individual positions
            tug_best_pos = []
            for k in range(num_tugs):
                best_k_res = None
                best_p = 0
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_insertion(t_id, k, p)
                    if res and (best_k_res is None or res['score'] < best_k_res['score']):
                        best_k_res = res
                        best_p = p
                if best_k_res:
                    tug_best_pos.append((k, best_p, best_k_res))
            
            tug_best_pos.sort(key=lambda x: x[2]['score'])
            for i in range(min(len(tug_best_pos), 5)):
                for j in range(i + 1, min(len(tug_best_pos), 5)):
                    k1, p1, r1 = tug_best_pos[i]
                    k2, p2, r2 = tug_best_pos[j]
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        sync_start = max(r1['start_t'], r2['start_t'])
                        if sync_start <= ps['task_time_window_upper'][t_id-1]:
                            options.append({
                                'cost': r1['fuel'] + r2['fuel'], 'tugs': [k1, k2], 'pos': [p1, p2],
                                'res': {**r1, 'start_t': sync_start}
                            })

        if not options: continue
        options.sort(key=lambda x: x['cost'])
        
        # Adaptive Regret Calculation
        best_cost = options[0]['cost']
        if len(options) > 1:
            regret = options[1]['cost'] - best_cost
            norm_regret = regret / (abs(best_cost) + 1.0)
        else:
            norm_regret = 0.5 # Default regret for single-option tasks
            
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        priority = norm_regret * 2.0 + (1.0 / (tw_width / ps['planning_horizon'] + 0.1)) + (min_hp / ps['avg_task_hp_demand'])
        task_candidates.append({'t_id': t_id, 'priority': priority, 'best': options[0]})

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
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}