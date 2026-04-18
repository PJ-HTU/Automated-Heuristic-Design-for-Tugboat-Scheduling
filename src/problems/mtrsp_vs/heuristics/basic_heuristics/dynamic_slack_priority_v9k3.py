from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def dynamic_slack_priority_v9k3(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Dynamic Slack-to-Fuel Efficiency (SFE) Heuristic:
    1. Evaluates tasks based on 'Temporal Tightness' (Slack) and 'Resource Demand'.
    2. For each task, finds the most fuel-efficient tugboat team by searching all insertion positions.
    3. Synchronizes team arrival to minimize idle time and fuel consumption.
    4. Uses a look-ahead fuel check to ensure route feasibility.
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

    def get_route_fuel(k: int, route: List[int]) -> float:
        total_f = 0.0
        prev = 0
        for t_idx in route:
            d_to = get_dist(prev, t_idx)
            l_to = sol.transit_speeds.get((k, prev, t_idx), 1)
            total_f += ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
            
            l_serv = sol.task_service_speeds.get(t_idx, 1)
            d_serv = ps['task_service_distance'][t_idx-1]
            total_f += ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
            prev = t_idx
        # Back to depot
        d_end = get_dist(prev, num_tasks + 1)
        l_end = sol.transit_speeds.get((k, prev, num_tasks + 1), 1)
        total_f += ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_end * (speed_vals[l_end]**2 / 1000.0)
        return total_f

    task_candidates = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        tug_options = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            fuel_cap = ps['tugboat_fuel_capacity'][k]
            curr_route_fuel = get_route_fuel(k, sol.routes[k])
            
            for p in range(len(sol.routes[k]) + 1):
                # Node info
                if p == 0:
                    prev_node, ready_t = 0, 0.0
                else:
                    prev_task = sol.routes[k][p-1]
                    prev_node = prev_task
                    ready_t = sol.task_start_times[prev_task] + (ps['task_service_distance'][prev_task-1] / speed_vals[sol.task_service_speeds[prev_task]])
                
                next_node = sol.routes[k][p] if p < len(sol.routes[k]) else num_tasks + 1
                next_start = sol.task_start_times[next_node] if next_node <= num_tasks else ps['planning_horizon']
                
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                
                # Find best speed combo for this tug at this position
                best_pos_cost = float('inf')
                best_pos_cfg = None
                
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    for l_serv in range(2): # Prefer efficient service
                        start_t = max(arr_t, tw_l)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t > ps['planning_horizon']: continue
                        
                        for l_from in range(3):
                            if end_t + (d_from / speed_vals[l_from]) > next_start: continue
                            
                            f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                            f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                            f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                            
                            # Marginal fuel increase
                            d_orig = get_dist(prev_node, next_node)
                            l_orig = sol.transit_speeds.get((k, prev_node, next_node), 1)
                            f_orig = ps['tugboat_beta'][k] * hp_k * d_orig * (speed_vals[l_orig]**2 / 1000.0)
                            
                            added_fuel = f_to + f_serv + f_from - f_orig
                            if curr_route_fuel + added_fuel <= fuel_cap:
                                if added_fuel < best_pos_cost:
                                    best_pos_cost = added_fuel
                                    best_pos_cfg = {
                                        'k': k, 'p': p, 'cost': added_fuel, 
                                        'start_t': start_t, 'l_to': l_to, 
                                        'l_serv': l_serv, 'l_from': l_from
                                    }
                if best_pos_cfg:
                    tug_options.append(best_pos_cfg)

        if not tug_options: continue
        
        # Team Selection: Sort by efficiency (cost per HP)
        tug_options.sort(key=lambda x: x['cost'] / ps['tugboat_horsepower'][x['k']])
        team = []
        team_hp = 0.0
        for opt in tug_options:
            if any(member['k'] == opt['k'] for member in team): continue
            team.append(opt)
            team_hp += ps['tugboat_horsepower'][opt['k']]
            if team_hp >= min_hp: break
            if len(team) >= max_tugs_allowed: break
            
        if team_hp >= min_hp:
            # Task priority = 1 / (slack * fuel_efficiency)
            max_team_start = max(m['start_t'] for m in team)
            slack = tw_u - max_team_start
            total_team_cost = sum(m['cost'] for m in team)
            priority = 1000.0 / (slack + 0.5) - (total_team_cost / 100.0)
            task_candidates.append({'t_id': t_id, 'team': team, 'priority': priority, 'start_t': max_team_start})

    if not task_candidates:
        return None, {}

    # Sort tasks by priority and attempt insertion
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    
    for cand in task_candidates:
        team = cand['team']
        # Synchronize service speed (slowest chosen speed for safety)
        sync_l_serv = max(m['l_serv'] for m in team)
        
        op = InsertTaskOperator(
            tugboat_ids=[m['k'] for m in team],
            task_id=cand['t_id'],
            positions=[m['p'] for m in team],
            start_time=cand['start_t'],
            service_speed=sync_l_serv,
            transit_speeds_to=[m['l_to'] for m in team],
            transit_speeds_from=[m['l_from'] for m in team]
        )
        
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}