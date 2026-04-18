from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_regret_frontier_h4m9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Regret Frontier Heuristic:
    - Uses normalized metrics to handle scale variance across instances.
    - Evaluates tugboat combinations more robustly for multi-tug tasks.
    - Incorporates a 'look-ahead' cost to depot to prevent fuel-starvation.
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

    # Instance-level normalization factors
    avg_fuel_coeff = sum(ps['tugboat_beta']) / num_tugs
    avg_hp = sum(ps['tugboat_horsepower']) / num_tugs
    # Typical fuel cost for a medium-distance transit to help normalize regret
    fuel_norm = avg_fuel_coeff * avg_hp * (ps.get('avg_intertask_dist', 10.0)) * (speed_vals[1]**2 / 1000.0)
    fuel_norm = max(fuel_norm, 1.0)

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

    # Pre-calculate tug states
    tug_states = [get_tug_state(k) for k in range(num_tugs)]
    
    task_evals = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_used = tug_states[k]
            d_to = get_dist(last_node, t_id)
            d_back = get_dist(t_id, num_tasks + 1) # Look-ahead to depot
            
            best_k_score = float('inf')
            best_k_cfg = None
            
            for l_to in range(3):
                arr_t = ready_t + (d_to / speed_vals[l_to])
                if arr_t > tw_u: continue
                
                for l_serv in range(3):
                    t_serv = d_serv / speed_vals[l_serv]
                    start_t = max(arr_t, tw_l)
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    # Conservative estimate for return fuel (medium speed)
                    f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_back * (speed_vals[1]**2 / 1000.0)
                    
                    if fuel_used + f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Score includes fuel and a normalized time penalty
                    # Penalizing late starts helps preserve window for future tasks
                    cost = (f_to + f_serv) + (start_t / ps['planning_horizon']) * fuel_norm
                    
                    if cost < best_k_score:
                        best_k_score = cost
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'cost': cost
                        }
            if best_k_cfg:
                tug_candidates.append(best_k_cfg)
        
        tug_candidates.sort(key=lambda x: x['cost'])
        
        # Build feasible combinations
        combinations = []
        for i in range(len(tug_candidates)):
            current_combo = []
            current_hp = 0.0
            current_total_cost = 0.0
            
            for j in range(i, len(tug_candidates)):
                cand = tug_candidates[j]
                current_combo.append(cand)
                current_hp += ps['tugboat_horsepower'][cand['k']]
                current_total_cost += cand['cost']
                
                if current_hp >= min_hp:
                    if len(current_combo) <= max_tugs_allowed:
                        sync_start = max(c['start_t'] for c in current_combo)
                        sync_l_serv = max(c['l_serv'] for c in current_combo)
                        # Re-verify if sync_start is feasible for all (time window)
                        if sync_start <= tw_u:
                            combinations.append({
                                'tugs': [c['k'] for c in current_combo],
                                'l_tos': [c['l_to'] for c in current_combo],
                                'l_serv': sync_l_serv,
                                'start_t': sync_start,
                                'total_cost': current_total_cost
                            })
                    break
            if len(combinations) >= 2: break

        if combinations:
            best = combinations[0]
            regret = (combinations[1]['total_cost'] - best['total_cost']) if len(combinations) > 1 else fuel_norm
            # Priority = Normalized Regret + Tightness Factor
            tightness = 1.0 / ((tw_u - tw_l) / ps['planning_horizon'] + 0.05)
            priority = (regret / fuel_norm) + (tightness * 0.2)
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
            transit_speeds_from=[1] * len(best['tugs']) # Default to medium for depot return
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}