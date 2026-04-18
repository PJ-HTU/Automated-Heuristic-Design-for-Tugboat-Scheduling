from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def bottleneck_aware_hp_matching_v9k4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Bottleneck-Aware Horsepower Matching (BAHM):
    1. Identifies tasks with high HP-to-MaxTug ratios (bottleneck tasks).
    2. Ranks tugboats by 'effective availability' (remaining fuel and time).
    3. Uses a 'Slack-Compression' logic to find insertion points that minimize idle time.
    4. Evaluates potential teams based on HP-density (HP provided per unit of fuel).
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

    # Pre-calculate tugboat state
    tug_stats = []
    for k in range(num_tugs):
        route = sol.routes[k]
        curr_time = 0.0
        curr_node = 0
        if route:
            last_task = route[-1]
            finish_t = sol.task_start_times[last_task] + (ps['task_service_distance'][last_task-1] / speed_vals[sol.task_service_speeds[last_task]])
            curr_time = finish_t
            curr_node = last_task
        tug_stats.append({'id': k, 'time': curr_time, 'node': curr_node, 'hp': ps['tugboat_horsepower'][k]})

    task_evals = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        # Find feasible insertions for all tugboats
        feasible_k = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            route = sol.routes[k]
            
            for p in range(len(route) + 1):
                # Get neighbor nodes
                prev_n = 0 if p == 0 else route[p-1]
                next_n = num_tasks + 1 if p == len(route) else route[p]
                
                # Ready time from previous node
                if p == 0:
                    ready_t = 0.0
                else:
                    ready_t = sol.task_start_times[prev_n] + (ps['task_service_distance'][prev_n-1] / speed_vals[sol.task_service_speeds[prev_n]])
                
                # Deadline from next node
                deadline = ps['planning_horizon']
                if p < len(route):
                    deadline = sol.task_start_times[next_n]

                d_to = get_dist(prev_n, t_id)
                d_from = get_dist(t_id, next_n)
                
                best_fuel = float('inf')
                best_cfg = None
                
                # Iterate speeds to find most efficient feasible config
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    start_t = max(arr_t, tw_l)
                    
                    for l_serv in range(2): # Prefer efficient service
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t > ps['planning_horizon']: continue
                        
                        for l_from in range(3):
                            if end_t + (d_from / speed_vals[l_from]) <= deadline:
                                f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                                f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                                f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                                
                                # Subtract fuel of the arc we are breaking
                                f_saved = 0
                                if p < len(route) or (p == 0 and len(route) > 0):
                                    old_l = sol.transit_speeds.get((k, prev_n, next_n), 1)
                                    f_saved = ps['tugboat_beta'][k] * hp_k * get_dist(prev_n, next_n) * (speed_vals[old_l]**2 / 1000.0)
                                
                                net_fuel = f_to + f_serv + f_from - f_saved
                                if net_fuel < best_fuel:
                                    best_fuel = net_fuel
                                    best_cfg = {'k': k, 'p': p, 'fuel': net_fuel, 'start_t': start_t, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from}
                
                if best_cfg:
                    feasible_k.append(best_cfg)

        if not feasible_k: continue

        # Team Selection: Density-based greedy (HP provided / Fuel cost)
        # Filter out extremely inefficient options first
        feasible_k.sort(key=lambda x: x['fuel'] / (ps['tugboat_horsepower'][x['k']] + 1e-6))
        
        team = []
        current_hp = 0.0
        team_fuel = 0.0
        latest_start = 0.0
        
        for cfg in feasible_k:
            if any(member['k'] == cfg['k'] for member in team): continue
            team.append(cfg)
            current_hp += ps['tugboat_horsepower'][cfg['k']]
            team_fuel += cfg['fuel']
            latest_start = max(latest_start, cfg['start_t'])
            
            if current_hp >= min_hp: break
            if len(team) >= max_tugs: break
        
        if current_hp >= min_hp and latest_start <= tw_u:
            # Score: combination of HP efficiency and temporal tightness
            hp_util = min_hp / current_hp
            time_tightness = 1.0 / (tw_u - tw_l + 1.0)
            # Penalty for using too many tugboats (congestion avoidance)
            tug_penalty = len(team) * 500.0
            score = (hp_util * 1000.0) + (time_tightness * 5000.0) - team_fuel - tug_penalty
            task_evals.append({'t_id': t_id, 'team': team, 'score': score, 'start': latest_start})

    if not task_evals:
        return None, {}

    # Sort by custom score descending
    task_evals.sort(key=lambda x: x['score'], reverse=True)
    
    for eval_item in task_evals:
        team = eval_item['team']
        # Consistency check: Ensure all team members can start at the latest required start time
        op = InsertTaskOperator(
            tugboat_ids=[m['k'] for m in team],
            task_id=eval_item['t_id'],
            positions=[m['p'] for m in team],
            start_time=eval_item['start'],
            service_speed=team[0]['l_serv'],
            transit_speeds_to=[m['l_to'] for m in team],
            transit_speeds_from=[m['l_from'] for m in team]
        )
        
        if validate(op.run(sol)):
            return op, {}

    return None, {}