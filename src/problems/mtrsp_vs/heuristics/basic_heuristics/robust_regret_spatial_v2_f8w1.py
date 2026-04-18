from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_regret_spatial_v2_f8w1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Robust Regret Spatial Insertion:
    1. Normalizes regret dynamically to handle varying instance scales.
    2. Incorporates a spatial 'detour' penalty to prioritize tasks that fit well geographically.
    3. Expanded multi-tug search logic across all route positions.
    4. Improved synchronization for collaborative tasks.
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
        # Evaluate speeds
        for l_to in [2, 1, 0]: # Try fast first to check feasibility
            arr_t = ready_t + (d_to / speed_vals[l_to])
            start_t = max(arr_t, tw_l)
            if start_t > tw_u: continue
            
            for l_serv in range(3):
                end_t = start_t + (d_serv / speed_vals[l_serv])
                if end_t > ps['planning_horizon']: continue
                
                # Check feasibility for next node
                l_from = -1
                if to_node <= num_tasks:
                    next_start = sol.task_start_times[to_node]
                    for lf in [0, 1, 2]:
                        if end_t + (d_from / speed_vals[lf]) <= next_start:
                            l_from = lf
                            break
                    if l_from == -1: continue
                else:
                    l_from = 1 # Default transit to depot
                
                # Fuel calculation
                hp = ps['tugboat_horsepower'][tug_id]
                f_to = ps['tugboat_beta'][tug_id] * hp * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * hp * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * hp * d_from * (speed_vals[l_from]**2 / 1000.0)
                
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    old_l = sol.transit_speeds.get((tug_id, from_node, to_node), 1)
                    f_old = ps['tugboat_beta'][tug_id] * hp * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                
                added_fuel = f_to + f_serv + f_from - f_old
                # Slack: favor solutions that don't push the task to the very end of the TW
                slack_ratio = (tw_u - start_t) / (tw_u - tw_l + 0.1)
                detour_ratio = (d_to + d_from) / (d_serv + 1.0)
                
                # Internal score for selecting best config for THIS tug/pos
                score = added_fuel - (slack_ratio * 50.0) + (detour_ratio * 10.0)

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {
                        'score': score, 'fuel': added_fuel, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t
                    }
        return best_cfg

    task_candidates = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_t = ps['task_max_tugs'][t_id - 1]
        options = []
        
        # 1. Try single-tugboat
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_single_tug(t_id, k, p)
                    if res:
                        options.append({'cost': res['fuel'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # 2. Try multi-tugboat (simplified search for efficiency)
        if not options and max_t > 1:
            # Look for top 2 tugs with best individual fits
            potential_tugs = []
            for k in range(num_tugs):
                best_k_res = None
                best_k_pos = -1
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_single_tug(t_id, k, p)
                    if res and (best_k_res is None or res['score'] < best_k_res['score']):
                        best_k_res = res
                        best_k_pos = p
                if best_k_res:
                    potential_tugs.append((k, best_k_pos, best_k_res))
            
            potential_tugs.sort(key=lambda x: x[2]['score'])
            if len(potential_tugs) >= 2:
                k1, p1, r1 = potential_tugs[0]
                k2, p2, r2 = potential_tugs[1]
                if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                    sync_start = max(r1['start_t'], r2['start_t'])
                    if sync_start <= ps['task_time_window_upper'][t_id-1]:
                        options.append({
                            'cost': r1['fuel'] + r2['fuel'],
                            'tugs': [k1, k2], 'pos': [p1, p2],
                            'res': {**r1, 'start_t': sync_start}
                        })

        if not options: continue
        options.sort(key=lambda x: x['cost'])
        
        # Calculate Robust Regret
        best = options[0]
        if len(options) > 1:
            # Normalize regret by the magnitude of the best cost to handle scale variance
            regret = (options[1]['cost'] - best['cost']) / (abs(best['cost']) + 10.0)
        else:
            regret = 0.5 # Default regret for limited options
            
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        hp_demand_factor = min_hp / (sum(ps['tugboat_horsepower']) / num_tugs)
        
        # Priority: Regret (multi-option), TW Tightness (urgency), HP Demand (difficulty)
        priority = (regret * 2.0) + (5.0 / (tw_width / ps['planning_horizon'] + 0.1)) + (hp_demand_factor * 1.5)
        
        task_candidates.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_candidates:
        return None, {}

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
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}