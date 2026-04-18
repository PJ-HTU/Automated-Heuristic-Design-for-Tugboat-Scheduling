from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union
import math

def temporal_spatial_density_regret_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Temporal-Spatial Density Regret Heuristic:
    1. Computes a density score for each task based on overlapping time windows and spatial proximity.
    2. Evaluates feasible tugboat teams using a 'min-impact' metric (fuel + time-window consumption).
    3. Selects tasks based on a weighted combination of regret and local competition density.
    4. Synchronizes tugboat arrivals and optimizes service speeds for the team.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    horizon = ps['planning_horizon']

    unsolved = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1000.0)

    # 1. Calculate Density Scores (Competition for the same time/space)
    density_scores = {}
    for t1 in unsolved:
        score = 0.0
        t1_l, t1_u = ps['task_time_window_lower'][t1-1], ps['task_time_window_upper'][t1-1]
        for t2 in unsolved:
            if t1 == t2: continue
            t2_l, t2_u = ps['task_time_window_lower'][t2-1], ps['task_time_window_upper'][t2-1]
            
            # Time overlap
            overlap = max(0, min(t1_u, t2_u) - max(t1_l, t2_l))
            if overlap > 0:
                d_space = get_dist(t1, t2)
                score += overlap / (d_space + 5.0) # Proximity weight
        density_scores[t1] = score

    # 2. Evaluate Tugboat-Task matching
    task_candidates = []
    
    # Pre-calculate current tugboat states
    tug_states = []
    for k in range(num_tugs):
        route = sol.routes[k]
        if not route:
            tug_states.append({'node': 0, 'time': 0.0, 'fuel': 0.0})
        else:
            # Reconstruct last known state
            last_task = route[-1]
            finish_t = sol.task_start_times[last_task] + (ps['task_service_distance'][last_task-1] / speed_vals[sol.task_service_speeds[last_task]])
            # Estimate fuel used (simplified)
            f_used = 0.0
            p_node = 0
            for r_task in route:
                d_t = get_dist(p_node, r_task)
                v_t = sol.transit_speeds.get((k, p_node, r_task), 1)
                f_used += ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_t * (speed_vals[v_t]**2 / 1000.0)
                d_s = ps['task_service_distance'][r_task-1]
                v_s = sol.task_service_speeds[r_task]
                f_used += ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_s * (speed_vals[v_s]**2 / 1000.0)
                p_node = r_task
            tug_states.append({'node': p_node, 'time': finish_t, 'fuel': f_used})

    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]

        feasible_tugs = []
        for k in range(num_tugs):
            state = tug_states[k]
            d_to = get_dist(state['node'], t_id)
            
            best_k_fuel = float('inf')
            best_k_cfg = None
            
            # Check transit speeds
            for l_to in [0, 1, 2]:
                arr_t = state['time'] + (d_to / speed_vals[l_to])
                if arr_t > tw_u: continue
                
                # Check service speeds (usually 0 or 1 for fuel efficiency)
                for l_serv in [0, 1]:
                    start_t = max(arr_t, tw_l)
                    end_t = start_t + (d_serv / speed_vals[l_serv])
                    if end_t > horizon: continue
                    
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    
                    if state['fuel'] + f_to + f_serv > ps['tugboat_fuel_capacity'][k]: continue
                    
                    if f_to + f_serv < best_k_fuel:
                        best_k_fuel = f_to + f_serv
                        best_k_cfg = {'k': k, 'fuel': f_to + f_serv, 'l_to': l_to, 'l_serv': l_serv, 'start_t': start_t}
            
            if best_k_cfg:
                feasible_tugs.append(best_k_cfg)

        if not feasible_tugs: continue
        
        # Sort tugs by fuel efficiency for this specific task
        feasible_tugs.sort(key=lambda x: x['fuel'])
        
        def find_best_team(options):
            team, current_hp, total_fuel, latest_start = [], 0.0, 0.0, 0.0
            for opt in options:
                team.append(opt)
                current_hp += ps['tugboat_horsepower'][opt['k']]
                total_fuel += opt['fuel']
                latest_start = max(latest_start, opt['start_t'])
                if current_hp >= min_hp:
                    if len(team) <= max_tugs:
                        return team, total_fuel, latest_start
                    break
            return None, float('inf'), 0.0

        team1, fuel1, start1 = find_best_team(feasible_tugs)
        if not team1: continue
        
        # Regret calculation: skip the most efficient tug
        team2, fuel2, _ = find_best_team(feasible_tugs[1:])
        regret = fuel2 - fuel1 if team2 else 800.0
        
        # Combine Regret with Density Score
        # High density + High regret = High priority
        priority = regret * 0.7 + (density_scores[t_id] * 50.0)
        task_candidates.append({
            't_id': t_id,
            'team': team1,
            'priority': priority,
            'start_t': start1,
            'l_serv': max(t['l_serv'] for t in team1) # Sync speed
        })

    if not task_candidates:
        return None, {}

    # Sort by priority descending
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)

    for cand in task_candidates:
        team = cand['team']
        # For InsertTaskOperator, we place it at the end of current routes
        op = InsertTaskOperator(
            tugboat_ids=[t['k'] for t in team],
            task_id=cand['t_id'],
            positions=[len(sol.routes[t['k']]) for t in team],
            start_time=cand['start_t'],
            service_speed=cand['l_serv'],
            transit_speeds_to=[t['l_to'] for t in team],
            transit_speeds_from=[1] * len(team) # Default return
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}