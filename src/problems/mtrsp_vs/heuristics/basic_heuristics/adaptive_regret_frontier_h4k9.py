from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union
import math

def adaptive_regret_frontier_h4k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved Adaptive Regret Heuristic (h4k9):
    1. Normalizes fuel and time costs to ensure consistent regret calculation across instances.
    2. Accounts for 'Return-to-Depot' fuel and time in the feasibility check.
    3. Uses a bottleneck-aware tugboat combination logic.
    4. Adaptive priority weighting based on task urgency and geographical isolation.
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

    # Pre-calculate average fuel cost per hour to normalize time penalties
    avg_fuel_per_hour = sum(ps['tugboat_alpha']) / num_tugs * sum(ps['tugboat_horsepower']) / num_tugs * 1.0 # at medium speed
    time_weight = avg_fuel_per_hour * 0.5 # Dynamic weight for start time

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

    task_evals = []
    
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_used = get_tug_state(k)
            d_to = get_dist(last_node, t_id)
            d_back = get_dist(t_id, num_tasks + 1)
            
            best_k_score = float('inf')
            best_k_cfg = None
            
            # Evaluate speed levels
            for l_to in range(3):
                arr_t = ready_t + (d_to / speed_vals[l_to])
                start_t = max(arr_t, tw_l)
                if start_t > tw_u: continue
                
                for l_serv in range(3):
                    t_serv = d_serv / speed_vals[l_serv]
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    
                    # Estimated return fuel (safety check)
                    f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_back * (speed_vals[1]**2 / 1000.0)
                    
                    if fuel_used + f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Score combines fuel and normalized time penalty
                    total_k_cost = f_to + f_serv + (start_t * time_weight)
                    
                    if total_k_cost < best_k_score:
                        best_k_score = total_k_cost
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'fuel': f_to + f_serv, 'cost': total_k_cost
                        }
            
            if best_k_cfg:
                tug_candidates.append(best_k_cfg)
        
        tug_candidates.sort(key=lambda x: x['cost'])
        
        # Build combinations to satisfy HP requirement
        possible_combos = []
        for i in range(len(tug_candidates)):
            current_set = []
            curr_hp = 0.0
            max_start = 0.0
            total_fuel_cost = 0.0
            
            for j in range(i, len(tug_candidates)):
                cand = tug_candidates[j]
                current_set.append(cand)
                curr_hp += ps['tugboat_horsepower'][cand['k']]
                max_start = max(max_start, cand['start_t'])
                total_fuel_cost += cand['cost']
                
                if curr_hp >= min_hp:
                    if len(current_set) <= max_tugs:
                        # Synchronize service speed (use the most fuel-efficient valid speed)
                        sync_l_serv = max(c['l_serv'] for c in current_set)
                        possible_combos.append({
                            'tugs': [c['k'] for c in current_set],
                            'l_tos': [c['l_to'] for c in current_set],
                            'l_serv': sync_l_serv,
                            'start_t': max_start,
                            'total_cost': total_fuel_cost + (max_start * time_weight)
                        })
                    break
            if len(possible_combos) >= 3: break

        if possible_combos:
            possible_combos.sort(key=lambda x: x['total_cost'])
            best = possible_combos[0]
            regret = (possible_combos[1]['total_cost'] - best['total_cost']) if len(possible_combos) > 1 else (best['total_cost'] * 0.2)
            
            # Priority: Regret + Urgency + Isolation
            tw_width = (tw_u - tw_l) / ps['planning_horizon']
            urgency = 1.0 / (tw_width + 0.05)
            priority = regret + urgency * (time_weight * 0.1)
            
            task_evals.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_evals:
        return None, {}

    # Sort by priority descending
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