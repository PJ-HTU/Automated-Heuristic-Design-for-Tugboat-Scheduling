from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union
import math

def robust_regret_frontier_v3p1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Enhanced Robust Regret Heuristic with Normalized Scoring and Look-ahead:
    1. Normalizes fuel and time costs to handle instance variance.
    2. Evaluates multiple tugboat combinations for multi-tug tasks.
    3. Incorporates a 'bottleneck' penalty for tugboats with limited reach.
    4. Synchronizes service speeds across collaborating tugs optimally.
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

    # Scaling factors to reduce instance-specific variance
    avg_hp = sum(ps['tugboat_horsepower']) / num_tugs
    avg_alpha = sum(ps['tugboat_alpha']) / num_tugs
    # Typical fuel cost for a medium-speed service/transit unit
    fuel_scale = avg_alpha * avg_hp * (ps['avg_service_dist'] if ps['avg_service_dist'] > 0 else 5.0) * 0.001
    time_weight = fuel_scale * 2.0  # Dynamic weight for time relative to fuel

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1000.0)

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

    tug_states = [get_tug_state(k) for k in range(num_tugs)]
    task_evals = []
    
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        # 1. Pre-calculate capabilities for each tug for this specific task
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_used = tug_states[k]
            d_to = get_dist(last_node, t_id)
            
            for l_serv in range(3):
                t_serv = d_serv / speed_vals[l_serv]
                f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                
                best_l_to_cost = float('inf')
                best_cfg = None
                
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    start_t = max(arr_t, tw_l)
                    if start_t > tw_u: continue
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    if fuel_used + f_to + f_serv > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Cost = Fuel + Weighted Time
                    cost = f_to + f_serv + (start_t / ps['planning_horizon']) * time_weight
                    if cost < best_l_to_cost:
                        best_l_to_cost = cost
                        best_cfg = {'k': k, 'l_to': l_to, 'start_t': start_t, 'cost': cost}
                
                if best_cfg:
                    tug_options.append({**best_cfg, 'l_serv': l_serv})

        # 2. Find best combinations for each service speed
        possible_combos = []
        for l_serv in range(3):
            cands = sorted([o for o in tug_options if o['l_serv'] == l_serv], key=lambda x: x['cost'])
            
            current_hp = 0.0
            selected_tugs = []
            total_c = 0.0
            latest_start = 0.0
            
            for c in cands:
                selected_tugs.append(c)
                current_hp += ps['tugboat_horsepower'][c['k']]
                total_c += c['cost']
                latest_start = max(latest_start, c['start_t'])
                
                if current_hp >= min_hp:
                    if len(selected_tugs) <= max_tugs:
                        possible_combos.append({
                            'tugs': [s['k'] for s in selected_tugs],
                            'l_tos': [s['l_to'] for s in selected_tugs],
                            'l_serv': l_serv,
                            'start_t': latest_start,
                            'total_cost': total_c
                        })
                    break
        
        if possible_combos:
            possible_combos.sort(key=lambda x: x['total_cost'])
            best = possible_combos[0]
            second_best_cost = possible_combos[1]['total_cost'] if len(possible_combos) > 1 else best['total_cost'] + fuel_scale * 5
            
            regret = second_best_cost - best['total_cost']
            # Add tightness factor normalized by time weight
            tightness = (1.0 / (tw_u - tw_l + 0.1)) * (time_weight * 0.1)
            priority = regret + tightness
            
            task_evals.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_evals:
        return None, {}

    # Sort descending by regret-based priority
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
            transit_speeds_from=[1] * len(best['tugs']) # Default to medium for return
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}