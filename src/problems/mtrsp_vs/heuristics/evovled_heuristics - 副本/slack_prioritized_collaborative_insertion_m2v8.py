from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def slack_prioritized_collaborative_insertion_m2v8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Slack-Prioritized Collaborative Insertion (m2v8):
    1. Prioritizes tasks based on 'Temporal Urgency' (Time Window + Distance from Depot).
    2. Evaluates insertions by maximizing 'Residual Slack' to maintain future flexibility.
    3. Uses a 'Fuel-Efficiency Ratio' to select tugboats for multi-tug tasks.
    4. Implements a look-ahead feasibility check for the entire route tail.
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

    def calculate_route_slack(tug_id: int, start_pos: int, current_end_time: float) -> float:
        """Calculates how much a route can be delayed at start_pos without breaking feasibility."""
        route = sol.routes[tug_id]
        if start_pos >= len(route):
            return ps['planning_horizon'] - current_end_time
        
        total_slack = ps['planning_horizon'] - current_end_time
        # Check against next task's window
        next_task = route[start_pos]
        tw_u = ps['task_time_window_upper'][next_task-1]
        # Distance from current end point to next task entrance
        # Note: current_end_time is when the tug finishes the NEW task
        d_to_next = get_dist(0, next_task) # Placeholder logic, refined in evaluate
        return total_slack

    def evaluate_tug_fit(task_id: int, tug_id: int, pos: int) -> Optional[dict]:
        route = sol.routes[tug_id]
        from_node = route[pos-1] if pos > 0 else 0
        to_node = route[pos] if pos < len(route) else num_tasks + 1
        
        # Calculate arrival time at task_id
        if pos == 0:
            ready_t = 0.0
        else:
            prev = route[pos-1]
            ready_t = sol.task_start_times[prev] + (ps['task_service_distance'][prev-1] / speed_vals[sol.task_service_speeds[prev]])

        d_to = get_dist(from_node, task_id)
        d_serv = ps['task_service_distance'][task_id - 1]
        d_from = get_dist(task_id, to_node)
        tw_l = ps['task_time_window_lower'][task_id-1]
        tw_u = ps['task_time_window_upper'][task_id-1]
        
        best_cfg = None
        # Try all speed levels
        for l_to in range(3):
            arr_t = ready_t + (d_to / speed_vals[l_to])
            start_t = max(arr_t, tw_l)
            if start_t > tw_u: continue
            
            for l_serv in range(3):
                end_t = start_t + (d_serv / speed_vals[l_serv])
                if end_t > ps['planning_horizon']: continue
                
                # Ripple check: Can we reach the next node in time?
                l_from = -1
                for lf in range(3):
                    arrival_next = end_t + (d_from / speed_vals[lf])
                    if to_node > num_tasks: # Returning to depot
                        if arrival_next <= ps['planning_horizon']:
                            l_from = lf; break
                    else: # Going to another task
                        if arrival_next <= sol.task_start_times[to_node]:
                            l_from = lf; break
                
                if l_from == -1: continue

                # Fuel and Slack
                hp = ps['tugboat_horsepower'][tug_id]
                f_to = ps['tugboat_beta'][tug_id] * hp * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * hp * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * hp * d_from * (speed_vals[l_from]**2 / 1000.0)
                
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    old_l = sol.transit_speeds.get((tug_id, from_node, to_node), 1)
                    f_old = ps['tugboat_beta'][tug_id] * hp * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                
                net_fuel = f_to + f_serv + f_from - f_old
                # Residual slack at this node
                node_slack = tw_u - start_t
                # Heuristic Score: Lower fuel is good, higher slack is good
                score = net_fuel - (node_slack * 5.0)

                if best_cfg is None or score < best_cfg['score']:
                    best_cfg = {'score': score, 'fuel': net_fuel, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t}
        return best_cfg

    scored_tasks = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        possible_insertions = []
        
        # 1. Single tug search
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_tug_fit(t_id, k, p)
                    if res:
                        possible_insertions.append({'cost': res['score'], 'fuel': res['fuel'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # 2. Multi-tug search (only if single failed or high HP)
        if (not possible_insertions or min_hp > 6000) and ps['task_max_tugs'][t_id-1] >= 2:
            # Sort tugs by remaining fuel capacity to balance load
            tug_indices = sorted(range(num_tugs), key=lambda x: ps['tugboat_fuel_capacity'][x], reverse=True)
            for i in range(min(10, num_tugs)):
                k1 = tug_indices[i]
                for j in range(i + 1, min(12, num_tugs)):
                    k2 = tug_indices[j]
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        # Try appending to both for multi-tug (common pattern)
                        r1 = evaluate_tug_fit(t_id, k1, len(sol.routes[k1]))
                        r2 = evaluate_tug_fit(t_id, k2, len(sol.routes[k2]))
                        if r1 and r2:
                            sync_t = max(r1['start_t'], r2['start_t'])
                            if sync_t <= ps['task_time_window_upper'][t_id-1]:
                                combined_fuel = r1['fuel'] + r2['fuel']
                                possible_insertions.append({
                                    'cost': combined_fuel * 1.2, # Penalty for using two tugs
                                    'fuel': combined_fuel, 'tugs': [k1, k2], 'pos': [len(sol.routes[k1]), len(sol.routes[k2])],
                                    'res': {**r1, 'start_t': sync_t}
                                })

        if not possible_insertions:
            continue
            
        possible_insertions.sort(key=lambda x: x['cost'])
        best_ins = possible_insertions[0]
        
        # Calculate Task Urgency (TW center + distance from depot)
        tw_center = (ps['task_time_window_lower'][t_id-1] + ps['task_time_window_upper'][t_id-1]) / 2.0
        dist_urgency = get_dist(0, t_id) / speed_vals[1]
        urgency = (ps['planning_horizon'] - tw_center) + dist_urgency
        
        scored_tasks.append({'t_id': t_id, 'urgency': urgency, 'best': best_ins})

    # Sort tasks by urgency (highest first)
    scored_tasks.sort(key=lambda x: x['urgency'], reverse=True)

    for task_info in scored_tasks:
        b = task_info['best']
        res = b['res']
        op = InsertTaskOperator(
            tugboat_ids=b['tugs'],
            task_id=task_info['t_id'],
            positions=b['pos'],
            start_time=res['start_t'],
            service_speed=res['l_serv'],
            transit_speeds_to=res['l_to'],
            transit_speeds_from=res['l_from']
        )
        if validate(op.run(sol)):
            return op, {}

    return None, {}