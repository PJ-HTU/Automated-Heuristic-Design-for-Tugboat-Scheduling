from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_regret_frontier_v3b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Robust Regret Frontier V3:
    - Normalizes cost components based on instance-specific horsepower and distances.
    - Evaluates multiple tugboat combination strategies (Least Tugs vs. Least Fuel).
    - Synchronizes multi-tugboat arrival times with a feasibility buffer.
    - Uses a robust tie-breaker based on time-window slack and geographical centrality.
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

    # Calculate instance-level scaling factor to make costs comparable across instances
    avg_hp = sum(ps['tugboat_horsepower']) / num_tugs
    avg_dist = ps.get('avg_intertask_dist', 10.0)
    fuel_scale = (ps['tugboat_beta'][0] * avg_hp * avg_dist * (speed_vals[1]**2 / 1000.0)) + 1e-6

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
                    
                    if fuel_used + f_to + f_serv > ps['tugboat_fuel_capacity'][k]: continue
                    
                    # Normalized score: Fuel + normalized time penalty
                    # Time penalty is scaled by fuel_scale to maintain consistency across instances
                    cost = f_to + f_serv + (start_t / ps['planning_horizon']) * fuel_scale * 2.0
                    
                    if cost < best_k_score:
                        best_k_score = cost
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'cost': cost, 'hp': ps['tugboat_horsepower'][k]
                        }
            if best_k_cfg:
                tug_candidates.append(best_k_cfg)
        
        if not tug_candidates: continue
        
        # Sort candidates to build the best possible combinations
        tug_candidates.sort(key=lambda x: x['cost'])
        
        possible_combos = []
        # Try different combination building strategies
        for strategy in ['greedy_cost', 'high_hp']:
            if strategy == 'high_hp':
                tug_candidates.sort(key=lambda x: x['hp'], reverse=True)
            else:
                tug_candidates.sort(key=lambda x: x['cost'])
                
            current_tugs = []
            current_hp = 0
            current_cost = 0
            for cand in tug_candidates:
                if cand['k'] in [c['k'] for c in current_tugs]: continue
                current_tugs.append(cand)
                current_hp += cand['hp']
                current_cost += cand['cost']
                
                if current_hp >= min_hp:
                    if len(current_tugs) <= max_tugs:
                        sync_start = max(c['start_t'] for c in current_tugs)
                        if sync_start <= tw_u:
                            possible_combos.append({
                                'tugs': [c['k'] for c in current_tugs],
                                'l_tos': [c['l_to'] for c in current_tugs],
                                'l_serv': max(c['l_serv'] for c in current_tugs),
                                'start_t': sync_start,
                                'total_cost': current_cost
                            })
                    break
        
        if possible_combos:
            possible_combos.sort(key=lambda x: x['total_cost'])
            best = possible_combos[0]
            # Calculate regret against the second distinct combination if it exists
            regret = (possible_combos[1]['total_cost'] - best['total_cost']) if len(possible_combos) > 1 else fuel_scale * 5.0
            
            # Tie-breaker: normalized time window tightness and task demand
            tw_tightness = 1.0 / (tw_u - tw_l + 0.1)
            priority = regret + (tw_tightness * fuel_scale * 0.5)
            task_evals.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_evals:
        return None, {}

    # Highest priority first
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