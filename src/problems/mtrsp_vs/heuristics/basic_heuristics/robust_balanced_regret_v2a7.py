from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_balanced_regret_v2a7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Robust Balanced Regret Insertion:
    1. Dynamically scales regret and priority based on instance-level statistics.
    2. Improves multi-tug synchronization by evaluating insertion points more broadly.
    3. Uses a stabilized scoring function to reduce performance variance across instances.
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

    # Instance-based scaling factors for stability
    avg_dist = ps.get('avg_intertask_dist', 10.0)
    avg_alpha = ps.get('avg_alpha', 0.16)
    ref_fuel_unit = avg_alpha * (sum(ps['tugboat_horsepower'])/num_tugs) * avg_dist * (1.0 / 1000.0)
    ref_fuel_unit = max(ref_fuel_unit, 1.0)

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
        for l_to in range(3):
            arr_t = ready_t + (d_to / speed_vals[l_to])
            start_t = max(arr_t, tw_l)
            if start_t > tw_u: continue
            
            for l_serv in range(3):
                end_t = start_t + (d_serv / speed_vals[l_serv])
                if end_t > ps['planning_horizon']: continue
                
                # Minimum speed required for transit to next node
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
                # Penalty for starting late in the window to protect future flexibility
                time_penalty = (start_t - tw_l) / (tw_u - tw_l + 0.1) * ref_fuel_unit
                score = added_fuel + time_penalty

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {
                        'score': score, 'fuel': added_fuel, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t
                    }
        return best_cfg

    task_candidates = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        options = []
        
        # 1. Single-tug options
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_insertion(t_id, k, p)
                    if res:
                        options.append({'cost': res['score'], 'fuel': res['fuel'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # 2. Multi-tug options (limited to pairs for stability and speed)
        if ps['task_max_tugs'][t_id-1] > 1:
            for k1 in range(num_tugs):
                hp1 = ps['tugboat_horsepower'][k1]
                if hp1 >= min_hp: continue # Prefer single if possible
                for k2 in range(k1 + 1, num_tugs):
                    if hp1 + ps['tugboat_horsepower'][k2] >= min_hp:
                        # Evaluate appending to both (standard multi-tug approach)
                        res1 = evaluate_insertion(t_id, k1, len(sol.routes[k1]))
                        res2 = evaluate_insertion(t_id, k2, len(sol.routes[k2]))
                        if res1 and res2:
                            sync_start = max(res1['start_t'], res2['start_t'])
                            if sync_start <= ps['task_time_window_upper'][t_id-1]:
                                options.append({
                                    'cost': res1['score'] + res2['score'], 
                                    'fuel': res1['fuel'] + res2['fuel'],
                                    'tugs': [k1, k2], 'pos': [len(sol.routes[k1]), len(sol.routes[k2])],
                                    'res': {**res1, 'start_t': sync_start}
                                })

        if not options: continue
        options.sort(key=lambda x: x['cost'])
        
        # Robust Regret Calculation
        best = options[0]
        if len(options) > 1:
            regret = options[1]['cost'] - best['cost']
        else:
            # Dynamic fallback regret based on instance fuel scale
            regret = ref_fuel_unit * 2.0
            
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        tw_tightness = 1.0 / (tw_width / ps['planning_horizon'] + 0.05)
        hp_demand_factor = min_hp / (sum(ps['tugboat_horsepower'])/num_tugs)
        
        # Priority combines scaled regret, normalized TW tightness, and HP demand
        priority = (regret / ref_fuel_unit) + (0.5 * tw_tightness) + (0.2 * hp_demand_factor)
        task_candidates.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_candidates:
        return None, {}

    # Sort by priority and try to apply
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
        # Final validation check
        if validate(op.run(sol)):
            return op, {}

    return None, {}