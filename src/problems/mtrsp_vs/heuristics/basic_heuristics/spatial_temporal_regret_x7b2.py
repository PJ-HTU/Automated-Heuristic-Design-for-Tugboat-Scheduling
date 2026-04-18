from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_regret_x7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Regret Heuristic:
    1. Evaluates tasks based on a 'Flexibility Loss' metric: how much of the remaining 
       planning horizon and task time window is consumed by the insertion.
    2. Uses a 'Tugboat Cohesion' logic for multi-tug tasks, ensuring synchronized 
       arrivals to minimize idle time at the task entrance.
    3. Implements a look-ahead regret that considers the 2nd best tugboat team 
       rather than just the 2nd best single tugboat.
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

    def get_tug_state(k: int):
        route = sol.routes[k]
        if not route:
            return 0, 0.0, ps['tugboat_fuel_capacity'][k]
        last_t = route[-1]
        finish_t = sol.task_start_times[last_t] + (ps['task_service_distance'][last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        # Approximate remaining fuel (simplified)
        return last_t, finish_t, ps['tugboat_fuel_capacity'][k]

    task_evals = []
    
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        # Team building: find all feasible single or double tugboat combinations
        valid_teams = []
        
        # Single tugboat teams
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                last_node, ready_t, _ = get_tug_state(k)
                dist_to = get_dist(last_node, t_id)
                # Check fastest possible arrival
                if ready_t + (dist_to / speed_vals[2]) <= tw_u:
                    valid_teams.append({'tugs': [k], 'last_nodes': [last_node], 'ready_times': [ready_t]})
        
        # Double tugboat teams (only if max_tugs > 1)
        if ps['task_max_tugs'][t_id-1] >= 2:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        ln1, rd1, _ = get_tug_state(k1)
                        ln2, rd2, _ = get_tug_state(k2)
                        if max(rd1 + get_dist(ln1, t_id)/speed_vals[2], rd2 + get_dist(ln2, t_id)/speed_vals[2]) <= tw_u:
                            valid_teams.append({'tugs': [k1, k2], 'last_nodes': [ln1, ln2], 'ready_times': [rd1, rd2]})

        if not valid_teams:
            continue

        team_costs = []
        for team in valid_teams:
            best_team_cfg = None
            # Evaluate speeds (Transit: Medium/Fast, Service: Slow/Medium)
            for l_to in [1, 2]:
                for l_serv in [0, 1]:
                    # Synchronized start time
                    arrival_times = [team['ready_times'][i] + (get_dist(team['last_nodes'][i], t_id) / speed_vals[l_to]) 
                                     for i in range(len(team['tugs']))]
                    start_t = max(max(arrival_times), tw_l)
                    
                    if start_t > tw_u: continue
                    if start_t + (d_serv / speed_vals[l_serv]) > ps['planning_horizon']: continue
                    
                    # Fuel calculation
                    total_f = 0
                    for i, k in enumerate(team['tugs']):
                        f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * get_dist(team['last_nodes'][i], t_id) * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        # Estimate return to depot (l=1)
                        f_ret = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * get_dist(t_id, num_tasks + 1) * (speed_vals[1]**2 / 1000.0)
                        total_f += (f_to + f_serv + f_ret)
                    
                    # Score = Fuel + Time Window Consumption Penalty
                    score = total_f + (start_t - tw_l) * 50.0
                    
                    if best_team_cfg is None or score < best_team_cfg['score']:
                        best_team_cfg = {'score': score, 'l_to': l_to, 'l_serv': l_serv, 'start_t': start_t}
            
            if best_team_cfg:
                team_costs.append({'team': team, 'cfg': best_team_cfg})

        if not team_costs:
            continue
            
        team_costs.sort(key=lambda x: x['cfg']['score'])
        
        # Regret calculation between different team compositions
        best_c = team_costs[0]['cfg']['score']
        regret = team_costs[1]['cfg']['score'] - best_c if len(team_costs) > 1 else 500.0
        
        # Priority: Regret + Urgency (Inverse of TW width) + HP requirement
        priority = regret + (200.0 / (tw_u - tw_l + 0.1)) + (min_hp / 100.0)
        task_evals.append({'t_id': t_id, 'priority': priority, 'best_team': team_costs[0]})

    if not task_evals:
        return None, {}

    # Sort by descending priority
    task_evals.sort(key=lambda x: x['priority'], reverse=True)

    for eval_item in task_evals:
        t_id = eval_item['t_id']
        team_data = eval_item['best_team']
        team = team_data['team']
        cfg = team_data['cfg']
        
        op = InsertTaskOperator(
            tugboat_ids=team['tugs'],
            task_id=t_id,
            positions=[len(sol.routes[k]) for k in team['tugs']],
            start_time=cfg['start_t'],
            service_speed=cfg['l_serv'],
            transit_speeds_to=[cfg['l_to']] * len(team['tugs']),
            transit_speeds_from=[1] * len(team['tugs'])
        )
        
        if validate(op.run(sol)):
            return op, {}

    return None, {}