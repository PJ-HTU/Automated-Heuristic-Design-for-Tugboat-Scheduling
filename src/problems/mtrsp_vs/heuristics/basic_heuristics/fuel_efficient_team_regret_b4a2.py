from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def fuel_efficient_team_regret_b4a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Fuel-Efficient Team Regret Heuristic:
    1. For each unsolved task, finds the two best feasible team assignments.
    2. Calculates 'Regret' (Cost Difference) and prioritizes high-regret tasks.
    3. Evaluates tugboats based on marginal fuel cost per HP and spatial overlap.
    4. Optimizes speeds to minimize fuel while maintaining a small time buffer.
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

    def get_tug_timings(k: int):
        route = sol.routes[k]
        timings = []
        for t in route:
            st = sol.task_start_times[t]
            dur = ps['task_service_distance'][t-1] / speed_vals[sol.task_service_speeds[t]]
            timings.append((t, st, st + dur))
        return timings

    task_insertion_options = {}

    # 1. Evaluate potential insertions for all unsolved tasks to calculate regret
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_t = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        tug_candidates = []
        for k in range(num_tugs):
            route = sol.routes[k]
            timings = get_tug_timings(k)
            hp_k = ps['tugboat_horsepower'][k]
            
            best_k_score = float('inf')
            best_k_cfg = None
            
            # Check all insertion positions
            for p in range(len(route) + 1):
                prev_n = route[p-1] if p > 0 else 0
                next_n = route[p] if p < len(route) else num_tasks + 1
                ready_t = timings[p-1][2] if p > 0 else 0.0
                deadline = sol.task_start_times[next_n] if p < len(route) else ps['planning_horizon']
                
                d_to = get_dist(prev_n, t_id)
                d_from = get_dist(t_id, next_n)

                # Try speed combinations (focusing on efficiency)
                for l_to in [0, 1, 2]:
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    for l_serv in [0, 1]: # Prefer slow/medium for service
                        start_t = max(arr_t, tw_l)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        
                        # Check transit to next node
                        l_from = -1
                        for lf in [0, 1, 2]:
                            if end_t + (d_from / speed_vals[lf]) <= deadline:
                                l_from = lf
                                break
                        if l_from == -1: continue
                        
                        # Fuel calculation
                        f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                        
                        # Score: Fuel normalized by HP contribution + small penalty for time
                        score = (f_to + f_serv + f_from) / hp_k + (end_t - ready_t) * 2.0
                        
                        if score < best_k_score:
                            best_k_score = score
                            best_k_cfg = {'k': k, 'p': p, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'arr_t': arr_t, 'hp': hp_k, 'score': score * hp_k}

            if best_k_cfg:
                tug_candidates.append(best_k_cfg)
        
        # Form team for this task
        tug_candidates.sort(key=lambda x: x['score'] / x['hp'])
        
        teams = []
        # Find top 2 best teams for regret calculation
        for start_idx in range(min(2, len(tug_candidates))):
            current_team = []
            acc_hp = 0.0
            team_cost = 0.0
            for i in range(start_idx, len(tug_candidates)):
                c = tug_candidates[i]
                current_team.append(c)
                acc_hp += c['hp']
                team_cost += c['score']
                if acc_hp >= min_hp:
                    if len(current_team) <= max_t:
                        teams.append({'cost': team_cost, 'configs': current_team})
                    break
        
        if teams:
            teams.sort(key=lambda x: x['cost'])
            regret = (teams[1]['cost'] - teams[0]['cost']) if len(teams) > 1 else (ps['penalty_weight'] / 10.0)
            task_insertion_options[t_id] = {'regret': regret, 'best_team': teams[0]}

    if not task_insertion_options:
        return None, {}

    # 2. Select task with highest regret
    sorted_tasks = sorted(task_insertion_options.items(), key=lambda x: x[1]['regret'], reverse=True)
    
    for t_id, data in sorted_tasks:
        team = data['best_team']
        configs = team['configs']
        
        # Synchronize start time
        final_start_t = max([c['arr_t'] for c in configs] + [ps['task_time_window_lower'][t_id-1]])
        
        # Check team internal consistency
        if final_start_t > ps['task_time_window_upper'][t_id-1]:
            continue
            
        op = InsertTaskOperator(
            tugboat_ids=[c['k'] for c in configs],
            task_id=t_id,
            positions=[c['p'] for c in configs],
            start_time=final_start_t,
            service_speed=configs[0]['l_serv'],
            transit_speeds_to=[c['l_to'] for c in configs],
            transit_speeds_from=[c['l_from'] for c in configs]
        )
        
        try:
            new_sol = op.run(sol)
            if validate(new_sol):
                return op, {}
        except:
            continue

    return None, {}