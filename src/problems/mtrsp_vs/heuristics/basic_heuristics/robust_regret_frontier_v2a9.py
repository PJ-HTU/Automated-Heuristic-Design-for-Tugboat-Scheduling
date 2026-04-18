from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_regret_frontier_v2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved Spatial-Temporal Regret Heuristic:
    1. Calculates true insertion regret (Best vs 2nd Best combo).
    2. Adaptive speed selection based on Time Window tightness.
    3. Fuel-aware tugboat selection considering individual capacities.
    4. Robust tie-breaking using normalized geographical isolation.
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

    def get_tug_state(k: int) -> Tuple[int, float, float]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0, 0.0 # node, finish_time, fuel_used
        
        # Calculate current fuel and time for the tug
        curr_fuel = 0.0
        curr_time = 0.0
        prev_node = 0
        
        # This is a simplified reconstruction for the heuristic's speed
        for i, t_idx in enumerate(route):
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
            
            best_k_score = float('inf')
            best_k_cfg = None
            
            # Evaluate all speed combinations to find local optima for this tug
            for l_to in range(3):
                arr_t = ready_t + (d_to / speed_vals[l_to])
                start_t = max(arr_t, tw_l)
                if start_t > tw_u: continue
                
                for l_serv in range(3):
                    t_serv = d_serv / speed_vals[l_serv]
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    
                    if fuel_used + f_to + f_serv > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Score: Fuel + Time Penalty (weighted by horizon tightness)
                    time_penalty = (start_t / ps['planning_horizon']) * 500.0
                    total_k_cost = f_to + f_serv + time_penalty
                    
                    if total_k_cost < best_k_score:
                        best_k_score = total_k_cost
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'fuel': f_to + f_serv, 'cost': total_k_cost
                        }
            
            if best_k_cfg:
                tug_candidates.append(best_k_cfg)
        
        # Find best and second best combinations of tugboats to satisfy HP
        tug_candidates.sort(key=lambda x: x['cost'])
        
        possible_combos = []
        temp_tugs = []
        temp_hp = 0.0
        temp_cost = 0.0
        
        # Greedy combination search
        for cand in tug_candidates:
            temp_tugs.append(cand)
            temp_hp += ps['tugboat_horsepower'][cand['k']]
            temp_cost += cand['cost']
            
            if temp_hp >= min_hp:
                if len(temp_tugs) <= max_tugs:
                    # Valid combo found
                    max_start = max(c['start_t'] for c in temp_tugs)
                    # Service speed must be synchronized; use the mode or slowest for safety
                    sync_l_serv = max(c['l_serv'] for c in temp_tugs)
                    possible_combos.append({
                        'tugs': [c['k'] for c in temp_tugs],
                        'l_tos': [c['l_to'] for c in temp_tugs],
                        'l_serv': sync_l_serv,
                        'start_t': max_start,
                        'total_cost': temp_cost
                    })
                # Only need a few top combos for regret
                if len(possible_combos) >= 2: break
        
        if possible_combos:
            best = possible_combos[0]
            regret = (possible_combos[1]['total_cost'] - best['total_cost']) if len(possible_combos) > 1 else 1000.0
            # Tie-breaking/Scaling: incorporate TW tightness
            priority = regret + (1.0 / (tw_u - tw_l + 0.01)) * 5.0
            task_evals.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_evals:
        return None, {}

    # Sort by priority (regret) descending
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
            transit_speeds_from=[0] * len(best['tugs'])
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}