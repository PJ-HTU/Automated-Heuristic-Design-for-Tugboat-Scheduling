from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union
import math

def spatial_cluster_regret_insertion_p9z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial Cluster Regret Heuristic:
    1. Prioritizes tasks based on a hybrid metric of Regret and Spatial-Temporal proximity to existing routes.
    2. Uses a 'Team-Building' logic for HP requirements, evaluating the regret between the best and second-best tugboat teams.
    3. Implements Marginal Fuel Efficiency (MFE) to select speeds that balance current fuel cost with future flexibility.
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
        return dist_mat.get(key, 1e5)

    def get_route_info(k: int) -> Tuple[int, float, float]:
        """Returns (last_node, finish_time, x_coord_proxy)"""
        route = sol.routes[k]
        if not route:
            return 0, 0.0, 0.0
        last_t = route[-1]
        l_serv = sol.task_service_speeds[last_t]
        finish_t = sol.task_start_times[last_t] + (ps['task_service_distance'][last_t-1] / speed_vals[l_serv])
        return last_t, finish_t, get_dist(0, last_t)

    # Calculate spatial centroids of active tugboats to guide clustering
    active_coords = [get_route_info(k)[2] for k in range(num_tugs) if sol.routes[k]]
    avg_dist_from_depot = sum(active_coords) / len(active_coords) if active_coords else 0.0

    task_evals = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        # Candidate tugs for this task
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t, _ = get_route_info(k)
            d_to = get_dist(last_node, t_id)
            
            # Find best (cheapest feasible) config for this tug to reach this task
            best_k_cfg = None
            for l_to in [0, 1, 2]:
                arr_t = ready_t + (d_to / speed_vals[l_to])
                start_t = max(arr_t, tw_l)
                if start_t <= tw_u:
                    for l_serv in [0, 1, 2]:
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t <= ps['planning_horizon']:
                            # Fuel cost estimate
                            f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                            f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                            cost = f_to + f_serv
                            if best_k_cfg is None or cost < best_k_cfg['cost']:
                                best_k_cfg = {'cost': cost, 'start_t': start_t, 'l_to': l_to, 'l_serv': l_serv}
            if best_k_cfg:
                tug_options.append((best_k_cfg['cost'], k, best_k_cfg))

        tug_options.sort()
        
        # Build feasible teams (sets of tugs meeting HP)
        possible_teams = []
        # Strategy: Greedy Team Formation for Regret
        current_team = []
        current_hp = 0.0
        current_cost = 0.0
        max_start = 0.0
        
        for cost, k, cfg in tug_options:
            current_team.append(k)
            current_hp += ps['tugboat_horsepower'][k]
            current_cost += cost
            max_start = max(max_start, cfg['start_t'])
            
            if current_hp >= min_hp and len(current_team) <= max_tugs_allowed:
                if max_start <= tw_u:
                    possible_teams.append({
                        'tugs': list(current_team),
                        'cost': current_cost,
                        'start_t': max_start,
                        'l_serv': cfg['l_serv'], # Simplified: use speed of last added tug
                        'l_to': cfg['l_to']
                    })
                if len(possible_teams) >= 2: break # Only need top 2 for regret
        
        if not possible_teams: continue

        best_team = possible_teams[0]
        regret = (possible_teams[1]['cost'] - best_team['cost']) if len(possible_teams) > 1 else (best_team['cost'] * 0.3)
        
        # Spatial-Temporal Score: prefer tasks close to depot/centroid and with tight windows
        dist_score = abs(get_dist(0, t_id) - avg_dist_from_depot)
        tw_tightness = 1.0 / (tw_u - tw_l + 0.1)
        priority = regret + (tw_tightness * 50.0) - (dist_score * 0.05)
        
        task_evals.append({'t_id': t_id, 'priority': priority, 'team': best_team})

    if not task_evals:
        return None, {}

    # Sort by priority descending
    task_evals.sort(key=lambda x: x['priority'], reverse=True)

    for eval_item in task_evals:
        team = eval_item['team']
        t_id = eval_item['t_id']
        
        # Determine transit_speeds_from: try to return to depot or stay put
        # For simplicity in this operator, we use slow speed (0) for return to depot
        op = InsertTaskOperator(
            tugboat_ids=team['tugs'],
            task_id=t_id,
            positions=[len(sol.routes[k]) for k in team['tugs']],
            start_time=team['start_t'],
            service_speed=team['l_serv'],
            transit_speeds_to=[team['l_to']] * len(team['tugs']),
            transit_speeds_from=[0] * len(team['tugs'])
        )
        
        if validate(op.run(sol)):
            return op, {}

    return None, {}