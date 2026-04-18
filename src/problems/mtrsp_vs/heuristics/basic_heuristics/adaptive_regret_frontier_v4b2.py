from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_regret_frontier_v4b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Regret Frontier Heuristic:
    1. Dynamic normalization of fuel and time costs based on instance statistics.
    2. Look-ahead fuel estimation including return-to-depot segments.
    3. Multi-tug synchronization logic for arrival and service times.
    4. Enhanced regret calculation with normalized temporal tightness.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    horizon = ps['planning_horizon']
    
    unsolved = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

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

    # Calculate instance-based normalization factors
    avg_alpha = sum(ps['tugboat_alpha']) / num_tugs
    avg_hp = sum(ps['tugboat_horsepower']) / num_tugs
    fuel_scale = avg_alpha * avg_hp * (speed_vals[1]**2 / 1000.0) # approx fuel per mile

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
            
            for l_to in range(3):
                arr_t = ready_t + (d_to / speed_vals[l_to])
                if arr_t > tw_u: continue
                start_t = max(arr_t, tw_l)
                
                for l_serv in range(3):
                    t_serv = d_serv / speed_vals[l_serv]
                    finish_t = start_t + t_serv
                    if finish_t > horizon: continue
                    
                    # Look-ahead: can we return to depot?
                    t_back = d_back / speed_vals[1] # assume med speed return
                    if finish_t + t_back > horizon: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_back * (speed_vals[1]**2 / 1000.0)
                    
                    if fuel_used + f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Multi-objective score: Fuel + normalized time usage
                    # We penalize using the tugboat's time early in the horizon
                    cost_metric = (f_to + f_serv) + (finish_t / horizon) * fuel_scale * 10.0
                    
                    if cost_metric < best_k_score:
                        best_k_score = cost_metric
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'cost': cost_metric
                        }
            
            if best_k_cfg:
                tug_candidates.append(best_k_cfg)
        
        tug_candidates.sort(key=lambda x: x['cost'])
        
        possible_combos = []
        # Try to find at least two valid combinations for regret calculation
        for start_idx in range(min(len(tug_candidates), 3)):
            temp_tugs = []
            temp_hp = 0.0
            temp_cost = 0.0
            
            for cand in tug_candidates[start_idx:]:
                temp_tugs.append(cand)
                temp_hp += ps['tugboat_horsepower'][cand['k']]
                temp_cost += cand['cost']
                if temp_hp >= min_hp:
                    if len(temp_tugs) <= max_tugs:
                        max_start = max(c['start_t'] for c in temp_tugs)
                        sync_l_serv = max(c['l_serv'] for c in temp_tugs)
                        if max_start <= tw_u:
                            possible_combos.append({
                                'tugs': [c['k'] for c in temp_tugs],
                                'l_tos': [c['l_to'] for c in temp_tugs],
                                'l_serv': sync_l_serv,
                                'start_t': max_start,
                                'total_cost': temp_cost
                            })
                    break
        
        if possible_combos:
            possible_combos.sort(key=lambda x: x['total_cost'])
            best = possible_combos[0]
            # Regret is the difference between best and second best combo
            regret = (possible_combos[1]['total_cost'] - best['total_cost']) if len(possible_combos) > 1 else (fuel_scale * 5.0)
            
            # Add a temporal urgency factor (normalized)
            tw_width = (tw_u - tw_l) / horizon
            urgency = 1.0 / (tw_width + 0.05)
            priority = regret + urgency * (fuel_scale / 2.0)
            
            task_evals.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_evals:
        return None, {}

    # Highest regret/priority first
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
            transit_speeds_from=[1] * len(best['tugs']) # Default to medium for safety
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}