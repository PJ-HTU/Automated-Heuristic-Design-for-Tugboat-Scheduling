from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_bottleneck_relief_f3a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    SpatialTemporalBottleneckRelief Heuristic:
    Identifies tasks that act as spatial or temporal bottlenecks and attempts to 
    insert them using horsepower-efficient teams and speed-elasticity optimization.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    get_ps = ps['get_problem_state']
    
    unsolved = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

    # Calculate current "load" on tugboats to identify underutilized assets
    tug_loads = [len(sol.routes[k]) for k in range(num_tugs)]
    
    # 1. Evaluate "Bottleneck Score" for each unsolved task
    # Score = (Distance from Depot / TW Width) * (Min HP / Avg Tug HP)
    task_bottlenecks = []
    avg_hp = sum(ps['tugboat_horsepower']) / num_tugs
    for t_id in unsolved:
        tw_width = max(0.1, ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1])
        dist_center = get_dist(0, t_id)
        hp_req = ps['task_min_horsepower'][t_id-1]
        
        # Tasks far from depot with tight windows and high HP are bottlenecks
        score = (dist_center / tw_width) * (hp_req / avg_hp)
        task_bottlenecks.append((score, t_id))
    
    task_bottlenecks.sort(key=lambda x: x[0], reverse=True)

    # 2. Try to solve the most critical bottlenecks first
    for _, t_id in task_bottlenecks[:10]:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_t_req = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]

        # Find potential tugboat-position candidates
        candidates = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            route = sol.routes[k]
            
            # Extract current timings for the route
            curr_nodes = [0] + route + [num_tasks + 1]
            node_ready_times = [0.0]
            node_start_times = [0.0]
            for r_task in route:
                s_t = sol.task_start_times[r_task]
                node_start_times.append(s_t)
                dur = ps['task_service_distance'][r_task-1] / speed_vals[sol.task_service_speeds[r_task]]
                node_ready_times.append(s_t + dur)
            node_ready_times.append(ps['planning_horizon']) # Depot end
            
            for p in range(len(route) + 1):
                prev_n = curr_nodes[p]
                next_n = curr_nodes[p+1]
                ready_t = node_ready_times[p]
                deadline = node_start_times[p+1] if p < len(route) else ps['planning_horizon']
                
                d_to = get_dist(prev_n, t_id)
                d_from = get_dist(t_id, next_n)
                
                # Optimization: Try to find a speed config that minimizes fuel
                # but allows the task to fit in this gap
                for l_serv in [0, 1]: # Slow or Medium service
                    for l_to in [1, 2, 0]: # Try Medium, then Fast, then Slow transit
                        arr_t = ready_t + (d_to / speed_vals[l_to])
                        start_t = max(arr_t, tw_l)
                        if start_t > tw_u: continue
                        
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        for l_from in [1, 0, 2]:
                            if end_t + (d_from / speed_vals[l_from]) <= deadline:
                                # Calculate marginal fuel
                                f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                                f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                                f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                                
                                # Heuristic cost: fuel + penalty for using over-powered tugs for small tasks
                                cost = (f_to + f_serv + f_from) * (1.0 + 0.1 * (hp_k / min_hp))
                                candidates.append({
                                    'k': k, 'p': p, 'cost': cost, 'start': start_t, 
                                    'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from
                                })
                                break # Found a viable l_from for this l_to/l_serv
                        if start_t <= tw_u: break # Found a viable l_to

        # 3. Team Formation (Greedy but HP-aware)
        candidates.sort(key=lambda x: x['cost'])
        team = []
        team_hp = 0.0
        team_max_start = 0.0
        
        for cand in candidates:
            if any(c['k'] == cand['k'] for c in team): continue
            team.append(cand)
            team_hp += ps['tugboat_horsepower'][cand['k']]
            team_max_start = max(team_max_start, cand['start'])
            
            if team_hp >= min_hp:
                # Synchronize start time for the team
                if team_max_start <= tw_u:
                    # Final check on service/transit speeds (use the common max start)
                    op = InsertTaskOperator(
                        tugboat_ids=[c['k'] for c in team],
                        task_id=t_id,
                        positions=[c['p'] for c in team],
                        start_time=team_max_start,
                        service_speed=team[0]['l_serv'], # Use first member's service speed choice
                        transit_speeds_to=[c['l_to'] for c in team],
                        transit_speeds_from=[c['l_from'] for c in team]
                    )
                    try:
                        if validate(op.run(sol)):
                            return op, {}
                    except:
                        pass
                # If team failed, reset and try next combination
                team = []
                team_hp = 0.0
                team_max_start = 0.0
            if len(team) >= max_t_req:
                team = []
                team_hp = 0.0
                team_max_start = 0.0

    return None, {}