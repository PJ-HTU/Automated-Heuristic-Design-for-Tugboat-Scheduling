from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_regret_frontier_v3b7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Robust Regret Frontier Heuristic v3b7:
    - Multi-tugboat subset optimization for HP requirements.
    - Normalized regret calculation to reduce instance-scale sensitivity.
    - Look-ahead feasibility for depot return.
    - Adaptive priority scoring combining regret, TW tightness, and HP demand.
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

    def get_tug_state(k: int) -> Tuple[int, float, float]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0, 0.0
        
        curr_fuel = 0.0
        curr_time = 0.0
        prev_node = 0
        
        for t_idx in route:
            d_to = get_dist(prev_node, t_idx)
            l_to = sol.transit_speeds.get((k, prev_node, t_idx), 1)
            f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
            
            start_t = sol.task_start_times[t_idx]
            l_serv = sol.task_service_speeds[t_idx]
            d_serv = ps['task_service_distance'][t_idx-1]
            f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
            
            curr_fuel += (f_to + f_serv)
            curr_time = start_t + (d_serv / speed_vals[l_serv])
            prev_node = t_idx
            
        return prev_node, curr_time, curr_fuel

    # Pre-calculate tug states
    tug_states = [get_tug_state(k) for k in range(num_tugs)]
    
    task_evals = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_used = tug_states[k]
            d_to = get_dist(last_node, t_id)
            d_back = get_dist(t_id, num_tasks + 1)
            
            best_k_cost = float('inf')
            best_k_cfg = None
            
            for l_serv in range(3):
                t_serv = d_serv / speed_vals[l_serv]
                f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    start_t = max(arr_t, tw_l)
                    if start_t > tw_u: continue
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    # Lookahead fuel for return to depot at medium speed
                    f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_back * (speed_vals[1]**2 / 1000.0)
                    
                    if fuel_used + f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Cost function: Fuel + subtle time preference
                    cost = f_to + f_serv + (start_t * 2.0)
                    if cost < best_k_cost:
                        best_k_cost = cost
                        best_k_cfg = {'k': k, 'l_to': l_to, 'l_serv': l_serv, 'start_t': start_t, 'cost': cost}
            
            if best_k_cfg:
                tug_options.append(best_k_cfg)
        
        tug_options.sort(key=lambda x: x['cost'])
        
        # Find best and second best valid combinations
        combos = []
        for l_serv_target in range(3):
            valid_tugs = [o for o in tug_options if o['l_serv'] == l_serv_target]
            current_hp = 0.0
            selected_tugs = []
            total_cost = 0.0
            latest_start = 0.0
            
            for tug_opt in valid_tugs:
                selected_tugs.append(tug_opt)
                current_hp += ps['tugboat_horsepower'][tug_opt['k']]
                total_cost += tug_opt['cost']
                latest_start = max(latest_start, tug_opt['start_t'])
                
                if current_hp >= min_hp:
                    if len(selected_tugs) <= max_tugs_allowed:
                        combos.append({
                            'tugs': [t['k'] for t in selected_tugs],
                            'l_tos': [t['l_to'] for t in selected_tugs],
                            'l_serv': l_serv_target,
                            'start_t': latest_start,
                            'total_cost': total_cost
                        })
                    break 
        
        if combos:
            combos.sort(key=lambda x: x['total_cost'])
            best = combos[0]
            # Regret is difference to second best combo, or a high penalty based on HP demand
            regret = (combos[1]['total_cost'] - best['total_cost']) if len(combos) > 1 else (min_hp * 0.1)
            
            # Priority: Regret + normalized TW pressure + HP difficulty
            tw_tightness = 1.0 / (tw_u - tw_l + 0.5)
            hp_weight = min_hp / sum(ps['tugboat_horsepower'])
            priority = regret + (tw_tightness * 10.0) + (hp_weight * 100.0)
            
            task_evals.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_evals:
        return None, {}

    # Sort tasks by descending priority
    task_evals.sort(key=lambda x: x['priority'], reverse=True)

    for eval_item in task_evals:
        best = eval_item['best']
        op = InsertTaskOperator(
            tugboat_ids=best['tugs'],
            task_id=eval_item['t_id'],
            positions=[len(sol.routes[k]) for k in best['tugs']],
            start_time=best['start_t'],
            service_speed=best['l_serv'],
            transit_speeds_to=best['l_tos'],
            transit_speeds_from=[1] * len(best['tugs']) # Default to medium speed return
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}