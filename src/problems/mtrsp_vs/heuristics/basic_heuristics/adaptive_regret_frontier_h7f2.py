from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_regret_frontier_h7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Regret-based Frontier Heuristic with Resource Efficiency Matching.
    Reduces variance by normalizing costs and penalizing HP-mismatch.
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

    # Pre-calculate instance-wide averages for normalization
    avg_fuel_coeff = sum(ps['tugboat_alpha']) / num_tugs
    avg_hp = sum(ps['tugboat_horsepower']) / num_tugs
    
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
        
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_used = tug_states[k]
            d_to = get_dist(last_node, t_id)
            d_back = get_dist(t_id, num_tasks + 1)
            
            best_k_score = float('inf')
            best_k_cfg = None
            
            for l_to in range(3):
                arr_t = ready_t + (d_to / speed_vals[l_to])
                start_t = max(arr_t, tw_l)
                if start_t > tw_u: continue
                
                for l_serv in range(3):
                    t_serv = d_serv / speed_vals[l_serv]
                    finish_t = start_t + t_serv
                    if finish_t > horizon: continue
                    
                    # Transit back estimate (safety check for feasibility)
                    if finish_t + (d_back / speed_vals[1]) > horizon: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    
                    if fuel_used + f_to + f_serv > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Normalized penalty for time and HP wastage
                    # Using a high-HP tug for a low-HP task is penalized to save big tugs
                    hp_waste = max(0, ps['tugboat_horsepower'][k] - min_hp) / avg_hp
                    time_usage = (finish_t / horizon)
                    
                    # Cost function: Fuel + HP Waste + Time Impact
                    score = (f_to + f_serv) + (hp_waste * 50.0) + (time_usage * 100.0)
                    
                    if score < best_k_score:
                        best_k_score = score
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'score': score
                        }
            
            if best_k_cfg:
                tug_candidates.append(best_k_cfg)
        
        tug_candidates.sort(key=lambda x: x['score'])
        possible_combos = []
        
        # Try to find the best 2 valid combinations for regret calculation
        # We use a slightly smarter greedy search for combos
        for i in range(min(len(tug_candidates), 5)):
            temp_tugs = []
            temp_hp = 0.0
            temp_score = 0.0
            for j in range(i, len(tug_candidates)):
                cand = tug_candidates[j]
                if len(temp_tugs) >= max_tugs: break
                temp_tugs.append(cand)
                temp_hp += ps['tugboat_horsepower'][cand['k']]
                temp_score += cand['score']
                if temp_hp >= min_hp:
                    max_start = max(c['start_t'] for c in temp_tugs)
                    sync_l_serv = max(c['l_serv'] for c in temp_tugs)
                    possible_combos.append({
                        'tugs': [c['k'] for c in temp_tugs],
                        'l_tos': [c['l_to'] for c in temp_tugs],
                        'l_serv': sync_l_serv,
                        'start_t': max_start,
                        'total_score': temp_score
                    })
                    break
            if len(possible_combos) >= 2: break

        if possible_combos:
            possible_combos.sort(key=lambda x: x['total_score'])
            best = possible_combos[0]
            regret = (possible_combos[1]['total_score'] - best['total_score']) if len(possible_combos) > 1 else (best['total_score'] * 0.5)
            
            # Priority: Regret + Urgency (Inverse of TW width) + Scarcity (Small TW upper bound)
            urgency = 1.0 / (tw_u - tw_l + 0.1)
            scarcity = (horizon - tw_u) / horizon
            priority = regret + (urgency * 20.0) + (scarcity * 10.0)
            
            task_evals.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_evals:
        return None, {}

    task_evals.sort(key=lambda x: x['priority'], reverse=True)

    for eval_item in task_evals:
        best = eval_item['best']
        # Use medium speed (1) for return to depot to keep the schedule realistic
        op = InsertTaskOperator(
            tugboat_ids=best['tugs'],
            task_id=eval_item['t_id'],
            positions=[len(sol.routes[k]) for k in best['tugs']],
            start_time=best['start_t'],
            service_speed=best['l_serv'],
            transit_speeds_to=best['l_tos'],
            transit_speeds_from=[1] * len(best['tugs'])
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}