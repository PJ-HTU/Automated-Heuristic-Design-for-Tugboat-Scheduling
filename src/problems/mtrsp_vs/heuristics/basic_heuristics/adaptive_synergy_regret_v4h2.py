from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_synergy_regret_v4h2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Synergy Regret Heuristic:
    1. Synchronized multi-tug evaluation: Ensures all tugs in a combo can meet at the same start_t.
    2. Dynamic weight scaling: Normalizes fuel and time penalties by instance statistics.
    3. Look-ahead fuel logic: Includes estimated return-to-depot fuel in feasibility checks.
    4. Enhanced Regret: Uses a composite priority of regret and time-window urgency.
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

    # Dynamic scaling factors
    avg_fuel_cap = sum(ps['tugboat_fuel_capacity']) / num_tugs
    time_scale = avg_fuel_cap / ps['planning_horizon'] if ps['planning_horizon'] > 0 else 1.0

    task_evals = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id-1]
        d_back = get_dist(t_id, num_tasks + 1)
        
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_used = get_tug_state(k)
            d_to = get_dist(last_node, t_id)
            
            best_k_for_speed = []
            for l_serv in range(3):
                t_serv = d_serv / speed_vals[l_serv]
                f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                # Estimate return fuel at medium speed (level 1)
                f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_back * (speed_vals[1]**2 / 1000.0)
                
                best_l_to = -1
                min_l_to_cost = float('inf')
                earliest_start = float('inf')
                
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    start_t = max(arr_t, tw_l)
                    if start_t > tw_u or start_t + t_serv > ps['planning_horizon']:
                        continue
                        
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    if fuel_used + f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]:
                        continue
                    
                    # Cost = Fuel + Normalized Time Penalty
                    cost = f_to + f_serv + (start_t * time_scale * 0.5)
                    if cost < min_l_to_cost:
                        min_l_to_cost = cost
                        best_l_to = l_to
                        earliest_start = start_t
                
                if best_l_to != -1:
                    best_k_for_speed.append({
                        'k': k, 'l_to': best_l_to, 'l_serv': l_serv,
                        'start_t': earliest_start, 'cost': min_l_to_cost,
                        'hp': ps['tugboat_horsepower'][k]
                    })
            if best_k_for_speed:
                tug_options.append(best_k_for_speed)

        # Evaluate potential combinations for each service speed level
        feasible_combos = []
        for l_serv in range(3):
            cands = []
            for tug_opts in tug_options:
                for opt in tug_opts:
                    if opt['l_serv'] == l_serv:
                        cands.append(opt)
            
            cands.sort(key=lambda x: x['cost'])
            
            temp_tugs, temp_hp, temp_cost = [], 0.0, 0.0
            for c in cands:
                temp_tugs.append(c)
                temp_hp += c['hp']
                temp_cost += c['cost']
                if temp_hp >= min_hp:
                    if len(temp_tugs) <= max_tugs:
                        actual_start = max(x['start_t'] for x in temp_tugs)
                        if actual_start <= tw_u:
                            feasible_combos.append({
                                'tugs': [x['k'] for x in temp_tugs],
                                'l_tos': [x['l_to'] for x in temp_tugs],
                                'l_serv': l_serv,
                                'start_t': actual_start,
                                'total_cost': temp_cost + (len(temp_tugs) * 10.0) # Small multi-tug penalty
                            })
                    break
        
        if feasible_combos:
            feasible_combos.sort(key=lambda x: x['total_cost'])
            best = feasible_combos[0]
            second_cost = feasible_combos[1]['total_cost'] if len(feasible_combos) > 1 else best['total_cost'] + 2000.0
            regret = second_cost - best['total_cost']
            # Priority: Regret + Urgency (inverse of TW width)
            urgency = 1.0 / (tw_u - tw_l + 0.1)
            priority = regret + (urgency * time_scale)
            task_evals.append({'t_id': t_id, 'priority': priority, 'best': best})

    if not task_evals:
        return None, {}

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
            transit_speeds_from=[1] * len(best['tugs']) # Default to medium for robustness
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}