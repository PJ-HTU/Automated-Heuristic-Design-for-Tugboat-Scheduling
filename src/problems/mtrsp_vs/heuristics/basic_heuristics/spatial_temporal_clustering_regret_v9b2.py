from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_clustering_regret_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatio-Temporal Clustering Regret Heuristic:
    Identifies 'bottleneck clusters' by evaluating task density in space and time.
    Prioritizes tasks that, if delayed, would force high-speed (high-fuel) transits 
    or cause cascading failures in dense task zones.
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

    # 1. Spatio-Temporal Density Analysis
    # Tasks in dense clusters are prioritized to prevent 'orphaned' tasks later
    task_density = {}
    for t1 in unsolved:
        neighbors = 0
        for t2 in unsolved:
            if t1 == t2: continue
            d = get_dist(t1, t2)
            tw_overlap = min(ps['task_time_window_upper'][t1-1], ps['task_time_window_upper'][t2-1]) - \
                         max(ps['task_time_window_lower'][t1-1], ps['task_time_window_lower'][t2-1])
            if d < ps.get('avg_intertask_dist', 10.0) * 1.5 and tw_overlap > -2.0:
                neighbors += 1
        task_density[t1] = neighbors

    def evaluate_insertion(task_id: int, tug_id: int, pos: int) -> Optional[dict]:
        route = sol.routes[tug_id]
        from_node = route[pos-1] if pos > 0 else 0
        to_node = route[pos] if pos < len(route) else num_tasks + 1
        
        # Calculate ready time at from_node
        if pos == 0:
            ready_t = 0.0
        else:
            prev_t = route[pos-1]
            ready_t = sol.task_start_times[prev_t] + (ps['task_service_distance'][prev_t-1] / speed_vals[sol.task_service_speeds[prev_t]])

        d_to = get_dist(from_node, task_id)
        d_serv = ps['task_service_distance'][task_id - 1]
        d_from = get_dist(task_id, to_node)
        
        tw_l = ps['task_time_window_lower'][task_id - 1]
        tw_u = ps['task_time_window_upper'][task_id - 1]
        
        best_cfg = None
        # Optimization: prioritize slower speeds for fuel efficiency
        for l_serv in [0, 1, 2]:
            for l_to in [0, 1, 2]:
                arr_t = ready_t + (d_to / speed_vals[l_to])
                start_t = max(arr_t, tw_l)
                if start_t > tw_u: continue
                
                end_t = start_t + (d_serv / speed_vals[l_serv])
                if end_t > ps['planning_horizon']: continue
                
                # Check impact on subsequent task if inserting in middle
                l_from = 0
                if to_node <= num_tasks:
                    next_start = sol.task_start_times[to_node]
                    # Must reach next task before its fixed start time
                    if end_t + (d_from / speed_vals[2]) > next_start: continue
                    for lf in [0, 1, 2]:
                        if end_t + (d_from / speed_vals[lf]) <= next_start:
                            l_from = lf
                            break
                
                # Fuel calculation (Objective)
                f_to = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                f_from = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * d_from * (speed_vals[l_from]**2 / 1000.0)
                
                f_old = 0
                if pos < len(route) or (pos == 0 and len(route) > 0):
                    old_l = sol.transit_speeds.get((tug_id, from_node, to_node), 1)
                    f_old = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * get_dist(from_node, to_node) * (speed_vals[old_l]**4 / 1000.0)
                
                cost = f_to + f_serv + f_from - f_old
                if best_cfg is None or cost < best_cfg['cost']:
                    best_cfg = {'cost': cost, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t}
            if best_cfg and l_serv == 0: break # Early exit if slow speed works
            
        return best_cfg

    scored_tasks = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        options = []
        
        # Try single tug
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp:
                # Evaluate both append and potential insertions
                for p in range(len(sol.routes[k]) + 1):
                    res = evaluate_insertion(t_id, k, p)
                    if res:
                        options.append({'cost': res['cost'], 'tugs': [k], 'pos': [p], 'res': res})
        
        # Try multi-tug (limited to pairs for efficiency)
        if not options and ps['task_max_tugs'][t_id-1] > 1:
            for k1 in range(num_tugs):
                for k2 in range(k1+1, num_tugs):
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        res1 = evaluate_insertion(t_id, k1, len(sol.routes[k1]))
                        res2 = evaluate_insertion(t_id, k2, len(sol.routes[k2]))
                        if res1 and res2:
                            sync_t = max(res1['start_t'], res2['start_t'])
                            if sync_t <= ps['task_time_window_upper'][t_id-1]:
                                options.append({
                                    'cost': res1['cost'] + res2['cost'], 
                                    'tugs': [k1, k2], 'pos': [len(sol.routes[k1]), len(sol.routes[k2])],
                                    'res': {**res1, 'start_t': sync_t}
                                })
        
        if options:
            options.sort(key=lambda x: x['cost'])
            best = options[0]
            regret = (options[1]['cost'] - best['cost']) if len(options) > 1 else 500.0
            # Priority: High density tasks with high regret and tight windows
            tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
            priority = (regret * 0.4) + (task_density[t_id] * 150.0) + (1.0 / (tw_width + 0.1) * 200.0)
            scored_tasks.append({'t_id': t_id, 'priority': priority, 'best': best})

    scored_tasks.sort(key=lambda x: x['priority'], reverse=True)

    for task_info in scored_tasks:
        b = task_info['best']
        r = b['res']
        op = InsertTaskOperator(
            tugboat_ids=b['tugs'],
            task_id=task_info['t_id'],
            positions=b['pos'],
            start_time=r['start_t'],
            service_speed=r['l_serv'],
            transit_speeds_to=[r['l_to']] * len(b['tugs']),
            transit_speeds_from=[r['l_from']] * len(b['tugs'])
        )
        if validate(op.run(sol)):
            return op, {}

    return None, {}