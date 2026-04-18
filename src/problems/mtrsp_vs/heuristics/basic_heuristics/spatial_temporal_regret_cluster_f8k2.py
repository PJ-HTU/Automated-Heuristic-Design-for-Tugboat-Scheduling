from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_regret_cluster_f8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Regret Clustering:
    1. Identifies task urgency using time-window pressure and HP demand.
    2. Clusters tugboats based on their spatio-temporal availability relative to task windows.
    3. Finds the most fuel-efficient tugboat team using a greedy HP-filling strategy.
    4. Evaluates insertions across all route positions with adaptive speed selection.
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

    def get_node_info(tug_id: int, pos: int) -> tuple[int, float]:
        route = sol.routes[tug_id]
        if pos == 0:
            return 0, 0.0
        prev_task = route[pos-1]
        start_t = sol.task_start_times[prev_task]
        v_s = speed_vals[sol.task_service_speeds[prev_task]]
        d_s = ps['task_service_distance'][prev_task-1]
        return prev_task, start_t + (d_s / v_s)

    task_evals = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        # 1. Find potential tugboat-position pairs for this task
        tug_options = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            for p in range(len(sol.routes[k]) + 1):
                from_node, ready_t = get_node_info(k, p)
                d_to = get_dist(from_node, t_id)
                
                # Check if even at max speed we can make it
                earliest_arr = ready_t + (d_to / speed_vals[2])
                if earliest_arr > tw_u:
                    continue
                
                # Calculate best speed/cost for this specific tug at this position
                best_tug_score = float('inf')
                best_cfg = None
                
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    start_t = max(arr_t, tw_l)
                    if start_t > tw_u: continue
                    
                    for l_serv in range(2): # Prefer slow/medium for service fuel
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t > ps['planning_horizon']: continue
                        
                        # Transit From logic (to next task or depot)
                        to_node = sol.routes[k][p] if p < len(sol.routes[k]) else num_tasks + 1
                        d_from = get_dist(t_id, to_node)
                        l_from = 0
                        if to_node <= num_tasks:
                            next_start = sol.task_start_times[to_node]
                            if end_t + (d_from / speed_vals[2]) > next_start: continue
                            for lf in range(3):
                                if end_t + (d_from / speed_vals[lf]) <= next_start:
                                    l_from = lf; break
                        
                        # Fuel Delta
                        f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                        f_old = 0
                        if p < len(sol.routes[k]) or (p == 0 and len(sol.routes[k]) > 0):
                            old_l = sol.transit_speeds.get((k, from_node, to_node), 1)
                            f_old = ps['tugboat_beta'][k] * hp_k * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                        
                        cost = f_to + f_serv + f_from - f_old
                        if cost < best_tug_score:
                            best_tug_score = cost
                            best_cfg = {'k': k, 'p': p, 'cost': cost, 'start_t': start_t, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from}
                
                if best_cfg:
                    tug_options.append(best_cfg)

        if not tug_options:
            continue

        # 2. Team formation: Greedy selection to satisfy HP
        tug_options.sort(key=lambda x: x['cost'] / ps['tugboat_horsepower'][x['k']])
        
        selected_team = []
        accumulated_hp = 0.0
        max_start_t = 0.0
        total_cost = 0.0
        
        for opt in tug_options:
            if opt['k'] in [s['k'] for s in selected_team]: continue
            selected_team.append(opt)
            accumulated_hp += ps['tugboat_horsepower'][opt['k']]
            max_start_t = max(max_start_t, opt['start_t'])
            total_cost += opt['cost']
            if accumulated_hp >= min_hp: break
            if len(selected_team) >= ps['task_max_tugs'][t_id-1]: break

        if accumulated_hp >= min_hp and max_start_t <= tw_u:
            # Calculate Regret (using cost of second best team-member vs first for simplicity)
            regret = tug_options[1]['cost'] - tug_options[0]['cost'] if len(tug_options) > 1 else 50.0
            urgency = 1.0 / (tw_u - tw_l + 0.1)
            priority = regret * 0.4 + urgency * 0.6
            task_evals.append({'t_id': t_id, 'team': selected_team, 'priority': priority, 'start_t': max_start_t})

    if not task_evals:
        return None, {}

    # 3. Apply the best task assignment
    task_evals.sort(key=lambda x: x['priority'], reverse=True)
    
    for eval_item in task_evals:
        team = eval_item['team']
        service_speed = team[0]['l_serv'] # Use speed from lead tug
        
        op = InsertTaskOperator(
            tugboat_ids=[s['k'] for s in team],
            task_id=eval_item['t_id'],
            positions=[s['p'] for s in team],
            start_time=eval_item['start_t'],
            service_speed=service_speed,
            transit_speeds_to=[s['l_to'] for s in team],
            transit_speeds_from=[s['l_from'] for s in team]
        )
        
        if validate(op.run(sol)):
            return op, {}

    return None, {}