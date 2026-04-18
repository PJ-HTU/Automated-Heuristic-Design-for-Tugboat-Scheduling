from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_frontier_regret_m4v1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Frontier Regret Heuristic:
    1. Synchronized Multi-Tug Evaluation: Evaluates tugs as a group with shared service speeds.
    2. Dynamic Cost Scaling: Normalizes fuel and time components to reduce instance sensitivity.
    3. Return-to-Depot Awareness: Accounts for fuel needed to return to depot in feasibility checks.
    4. Robust Regret: Uses a combination of cost-regret and time-window tightness.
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

    # Pre-calculate tug states to avoid redundant loops
    tug_states = []
    for k in range(num_tugs):
        route = sol.routes[k]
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
        tug_states.append({'node': prev_node, 'time': curr_time, 'fuel': curr_fuel})

    # Scaling factor for time vs fuel: approx average fuel for 1 hour of medium speed service
    avg_alpha = sum(ps['tugboat_alpha']) / num_tugs
    avg_hp = sum(ps['tugboat_horsepower']) / num_tugs
    time_unit_cost = avg_alpha * avg_hp * 1.0 # Cost of 1 hour service at medium speed

    task_evals = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        # Evaluate all service speeds for this task
        speed_options = []
        for l_serv in range(3):
            t_serv = d_serv / speed_vals[l_serv]
            tug_scores = []
            
            for k in range(num_tugs):
                state = tug_states[k]
                d_to = get_dist(state['node'], t_id)
                d_back = get_dist(t_id, num_tasks + 1)
                
                best_k_transit = float('inf')
                best_k_cfg = None
                
                for l_to in range(3):
                    arr_t = state['time'] + (d_to / speed_vals[l_to])
                    start_t = max(arr_t, tw_l)
                    if start_t > tw_u or start_t + t_serv > ps['planning_horizon']:
                        continue
                        
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    # Estimate return fuel (conservative)
                    f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_back * (speed_vals[1]**2 / 1000.0)
                    
                    if state['fuel'] + f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]:
                        continue
                    
                    # Cost = Fuel + Normalized Time Penalty
                    cost = f_to + f_serv + (start_t * time_unit_cost * 0.5)
                    if cost < best_k_transit:
                        best_k_transit = cost
                        best_k_cfg = {'k': k, 'l_to': l_to, 'start_t': start_t, 'cost': cost}
                
                if best_k_cfg:
                    tug_scores.append(best_k_cfg)
            
            # Try to satisfy HP requirement for this l_serv
            tug_scores.sort(key=lambda x: x['cost'])
            current_hp = 0
            selected_tugs = []
            max_start = 0
            total_cost = 0
            
            for ts in tug_scores:
                selected_tugs.append(ts)
                current_hp += ps['tugboat_horsepower'][ts['k']]
                total_cost += ts['cost']
                max_start = max(max_start, ts['start_t'])
                if current_hp >= min_hp:
                    if len(selected_tugs) <= max_tugs:
                        speed_options.append({
                            'tugs': [x['k'] for x in selected_tugs],
                            'l_tos': [x['l_to'] for x in selected_tugs],
                            'l_serv': l_serv,
                            'start_t': max_start,
                            'total_cost': total_cost
                        })
                    break
        
        if speed_options:
            speed_options.sort(key=lambda x: x['total_cost'])
            best = speed_options[0]
            # Regret is difference between best speed choice and second best speed choice OR second best tug combo
            regret = (speed_options[1]['total_cost'] - best['total_cost']) if len(speed_options) > 1 else (total_cost * 0.2)
            # Add TW tightness to priority
            priority = regret + (time_unit_cost * 2.0 / (tw_u - tw_l + 0.1))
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
            transit_speeds_from=[1] * len(best['tugs']) # Default to medium for return
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}