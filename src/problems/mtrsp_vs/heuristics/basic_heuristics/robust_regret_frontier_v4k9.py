from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_regret_frontier_v4k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Enhanced Regret Heuristic with Synchronized Group Evaluation:
    1. Synchronizes start times and service speeds for multi-tug tasks during evaluation.
    2. Adaptively weights time vs fuel based on instance time-window tightness.
    3. Factors in the return-to-depot transit cost for more realistic long-term planning.
    4. Improved tie-breaking using normalized task urgency.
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

    # Adaptive parameter: Weight time penalty based on average TW width
    avg_tw = ps.get('avg_tw_width', 5.0)
    time_weight = 1000.0 / (avg_tw + 0.1)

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
        
        # Pre-calculate possible costs for each tugboat for this task
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_used = tug_states[k]
            d_to = get_dist(last_node, t_id)
            d_back = get_dist(t_id, num_tasks + 1)
            
            for l_to in range(3):
                arr_t = ready_t + (d_to / speed_vals[l_to])
                if arr_t > tw_u: continue
                
                f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                
                for l_serv in range(3):
                    t_serv = d_serv / speed_vals[l_serv]
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    
                    # Estimate return fuel (conservative)
                    f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_back * (speed_vals[1]**2 / 1000.0)
                    
                    if fuel_used + f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]:
                        continue
                        
                    tug_options.append({
                        'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                        'arr_t': arr_t, 'f_incurred': f_to + f_serv,
                        'hp': ps['tugboat_horsepower'][k]
                    })

        # Group tugs by service speed to ensure synchronization
        possible_combos = []
        for sync_l_serv in range(3):
            speed_filtered = [o for o in tug_options if o['l_serv'] == sync_l_serv]
            if not speed_filtered: continue
            
            # Sort by arrival time primarily, then fuel
            speed_filtered.sort(key=lambda x: (x['arr_t'], x['f_incurred']))
            
            current_tugs = []
            current_hp = 0.0
            for opt in speed_filtered:
                current_tugs.append(opt)
                current_hp += opt['hp']
                
                if current_hp >= min_hp:
                    if len(current_tugs) <= max_tugs:
                        start_t = max(tw_l, max(c['arr_t'] for c in current_tugs))
                        if start_t <= tw_u and start_t + (d_serv/speed_vals[sync_l_serv]) <= ps['planning_horizon']:
                            total_f = sum(c['f_incurred'] for c in current_tugs)
                            score = total_f + (start_t * time_weight)
                            possible_combos.append({
                                'tugs': [c['k'] for c in current_tugs],
                                'l_tos': [c['l_to'] for c in current_tugs],
                                'l_serv': sync_l_serv,
                                'start_t': start_t,
                                'total_cost': score
                            })
                    break # Found best combo for this specific speed level

        if possible_combos:
            possible_combos.sort(key=lambda x: x['total_cost'])
            best = possible_combos[0]
            regret = (possible_combos[1]['total_cost'] - best['total_cost']) if len(possible_combos) > 1 else 500.0
            # Priority: Regret + Urgency (Inverse of TW width)
            urgency = 1.0 / (tw_u - tw_l + 0.5)
            task_evals.append({'t_id': t_id, 'priority': regret + urgency * 50.0, 'best': best})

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