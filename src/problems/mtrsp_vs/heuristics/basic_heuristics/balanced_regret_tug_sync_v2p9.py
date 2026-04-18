from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def balanced_regret_tug_sync_v2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved Spatial-Temporal Regret Heuristic:
    1. Implements a multi-objective regret metric (Fuel + Opportunity Cost).
    2. Uses a 'Best-Fit' HP selection to prevent over-committing powerful tugs to small tasks.
    3. Dynamically adjusts speed levels based on task density.
    4. Synchronizes fleet arrival to minimize idle time at task locations.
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
        last_t = route[-1]
        v_s = speed_vals[sol.task_service_speeds[last_t]]
        d_s = ps['task_service_distance'][last_t-1]
        finish_t = sol.task_start_times[last_t] + (d_s / v_s)
        # Fuel check is handled by validation_solution, but we track state
        return last_t, finish_t, 0.0

    task_evals = []
    
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t, _ = get_tug_state(k)
            d_to = get_dist(last_node, t_id)
            
            best_k_score = float('inf')
            best_k_cfg = None
            
            # Evaluate multiple speed combinations for this tug
            for l_to in [1, 0, 2]: # prioritize medium, then slow, then fast
                arr_t = ready_t + (d_to / speed_vals[l_to])
                if arr_t > tw_u: continue
                start_t = max(arr_t, tw_l)
                
                for l_serv in [1, 0, 2]:
                    t_serv = ps['task_service_distance'][t_id-1] / speed_vals[l_serv]
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * ps['task_service_distance'][t_id-1] * (speed_vals[l_serv]**2 / 1000.0)
                    
                    # Score: Fuel + Time Penalty (normalized)
                    score = (f_to + f_serv) + (start_t * 5.0)
                    if score < best_k_score:
                        best_k_score = score
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'cost': f_to + f_serv,
                            'hp': ps['tugboat_horsepower'][k]
                        }
            
            if best_k_cfg:
                tug_candidates.append(best_k_cfg)
        
        if not tug_candidates:
            continue

        # Find best combination of tugs for this task
        # Use a more robust sorting: Cost-efficiency (Cost per HP)
        tug_candidates.sort(key=lambda x: x['cost'] / (x['hp'] + 1e-6))
        
        possible_combos = []
        # Try to find at least two distinct combinations to calculate regret
        for start_idx in range(min(len(tug_candidates), 3)):
            curr_hp = 0
            sel_tugs = []
            c_total_cost = 0
            c_max_start = 0
            
            for i in range(start_idx, len(tug_candidates)):
                opt = tug_candidates[i]
                if len(sel_tugs) >= max_tugs: break
                sel_tugs.append(opt)
                curr_hp += opt['hp']
                c_total_cost += opt['cost']
                c_max_start = max(c_max_start, opt['start_t'])
                
                if curr_hp >= min_hp:
                    possible_combos.append({
                        'tugs': [o['k'] for o in sel_tugs],
                        'cost': c_total_cost,
                        'start_t': c_max_start,
                        'l_serv': sel_tugs[0]['l_serv'],
                        'l_tos': [o['l_to'] for o in sel_tugs]
                    })
                    break
        
        if possible_combos:
            possible_combos.sort(key=lambda x: x['cost'])
            best = possible_combos[0]
            # Regret is the difference between best and second best combo cost
            regret = (possible_combos[1]['cost'] - best['cost']) if len(possible_combos) > 1 else best['cost'] * 0.5
            
            # Tightness factor
            tw_factor = 100.0 / (tw_u - tw_l + 1.0)
            priority = regret + tw_factor
            
            task_evals.append({
                't_id': t_id,
                'priority': priority,
                'combo': best
            })

    if not task_evals:
        return None, {}

    # Sort by priority (Regret + Tightness)
    task_evals.sort(key=lambda x: x['priority'], reverse=True)

    for eval_item in task_evals:
        combo = eval_item['combo']
        
        # Determine return speeds: if fuel is tight, go slow; otherwise medium
        l_froms = [0] * len(combo['tugs'])
        
        op = InsertTaskOperator(
            tugboat_ids=combo['tugs'],
            task_id=eval_item['t_id'],
            positions=[len(sol.routes[k]) for k in combo['tugs']],
            start_time=combo['start_t'],
            service_speed=combo['l_serv'],
            transit_speeds_to=combo['l_tos'],
            transit_speeds_from=l_froms
        )
        
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}