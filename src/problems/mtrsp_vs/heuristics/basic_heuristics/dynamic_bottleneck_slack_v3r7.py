from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def dynamic_bottleneck_slack_v3r7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Dynamic Bottleneck & Slack Optimization Heuristic:
    1. Identifies 'Bottleneck Tugboats' by analyzing HP demand across all unsolved tasks.
    2. Scores tasks based on a combination of time-window tightness and reliance on bottleneck tugboats.
    3. For each task, performs a multi-objective speed search (Fuel vs. Slack).
    4. Synchronizes multi-tugboat arrivals to maximize remaining route flexibility.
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

    # 1. Bottleneck Analysis: Which tugboats are most needed?
    tug_demand = [0.0] * num_tugs
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id-1]
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp * 0.5: # Tug can contribute significantly
                tug_demand[k] += 1.0
    
    # 2. Evaluate Task Priority
    task_candidates = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_t_req = ps['task_max_tugs'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        # Find all feasible tugboat-position insertions
        tug_options = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            route = sol.routes[k]
            
            # Pre-calculate route timings
            timings = [(0.0, 0.0, 0)]
            for r_t in route:
                s_t = sol.task_start_times[r_t]
                dur = ps['task_service_distance'][r_t-1] / speed_vals[sol.task_service_speeds[r_t]]
                timings.append((s_t, s_t + dur, r_t))
            
            for p in range(len(route) + 1):
                prev_node = timings[p][2]
                ready_t = timings[p][1]
                next_node = route[p] if p < len(route) else num_tasks + 1
                deadline = sol.task_start_times[next_node] if next_node <= num_tasks else ps['planning_horizon']
                
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                
                best_k_score = float('inf')
                best_k_cfg = None
                
                # Search for speed levels
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    for l_serv in range(3):
                        start_t = max(arr_t, tw_l)
                        duration = d_serv / speed_vals[l_serv]
                        end_t = start_t + duration
                        if end_t > ps['planning_horizon']: continue
                        
                        for l_from in range(3):
                            finish_t = end_t + (d_from / speed_vals[l_from])
                            if finish_t <= deadline:
                                # Multi-objective: Fuel + Time Slack Penalty
                                f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                                f_sv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                                f_fr = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                                slack = deadline - finish_t
                                
                                # High slack is good, high fuel is bad
                                score = (f_to + f_sv + f_fr) + (10.0 / (slack + 0.1))
                                
                                if score < best_k_score:
                                    best_k_score = score
                                    best_k_cfg = {
                                        'k': k, 'p': p, 'score': score, 'fuel': f_to+f_sv+f_fr,
                                        'arr_t': arr_t, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from
                                    }
                if best_k_cfg:
                    tug_options.append(best_k_cfg)

        # 3. Team Selection (Bottleneck-Aware)
        # Sort by efficiency adjusted by tugboat bottleneck demand
        tug_options.sort(key=lambda x: x['score'] * (1.0 + 0.2 * tug_demand[x['k']]))
        
        team = []
        current_hp = 0.0
        team_max_arr = 0.0
        for opt in tug_options:
            if any(m['k'] == opt['k'] for m in team): continue
            team.append(opt)
            current_hp += ps['tugboat_horsepower'][opt['k']]
            team_max_arr = max(team_max_arr, opt['arr_t'])
            if current_hp >= min_hp or len(team) >= max_t_req: break
            
        if current_hp >= min_hp:
            # Task priority: Tight TW + HP Demand + Team Efficiency
            tw_tightness = 1.0 / (tw_u - tw_l + 0.5)
            hp_weight = min_hp / (sum(ps['tugboat_horsepower']) / num_tugs)
            task_priority = (tw_tightness * 0.5) + (hp_weight * 0.3) - (len(team) * 0.1)
            task_candidates.append({
                't_id': t_id, 'team': team, 'priority': task_priority, 'start_t': max(team_max_arr, tw_l)
            })

    if not task_candidates:
        return None, {}

    # Sort by priority and try to apply
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    
    for cand in task_candidates:
        team = cand['team']
        # Use the service speed of the most powerful tug in the team for consistency
        main_tug = max(team, key=lambda x: ps['tugboat_horsepower'][x['k']])
        
        op = InsertTaskOperator(
            tugboat_ids=[m['k'] for m in team],
            task_id=cand['t_id'],
            positions=[m['p'] for m in team],
            start_time=cand['start_t'],
            service_speed=main_tug['l_serv'],
            transit_speeds_to=[m['l_to'] for m in team],
            transit_speeds_from=[m['l_from'] for m in team]
        )
        
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}