from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def slack_optimized_multi_tug_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Slack-Optimized Multi-Tug Heuristic:
    1. Prioritizes tasks based on a 'Slack-to-Fuel' efficiency ratio.
    2. Dynamically builds tugboat teams by evaluating the marginal 'Time-Fuel' displacement.
    3. Synchronizes service speeds based on the most constrained tugboat in the team.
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

    def get_tug_ready_time(k: int, pos: int) -> float:
        if pos == 0: return 0.0
        prev_task = sol.routes[k][pos-1]
        start_t = sol.task_start_times[prev_task]
        v_s = speed_vals[sol.task_service_speeds[prev_task]]
        d_s = ps['task_service_distance'][prev_task-1]
        return start_t + (d_s / v_s)

    task_evals = []
    
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs_allowed = ps['task_max_tugs'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        # Step 1: Find all feasible insertion points for all tugboats
        tug_options = []
        for k in range(num_tugs):
            route = sol.routes[k]
            hp_k = ps['tugboat_horsepower'][k]
            
            for p in range(len(route) + 1):
                prev_n = route[p-1] if p > 0 else 0
                next_n = route[p] if p < len(route) else num_tasks + 1
                ready_t = get_tug_ready_time(k, p)
                deadline = sol.task_start_times[next_n] if next_n <= num_tasks else ps['planning_horizon']
                
                d_to = get_dist(prev_n, t_id)
                d_from = get_dist(t_id, next_n)
                
                # Evaluate best transit speeds for this tug
                best_k_cfg = None
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    # Check if any service speed works
                    for l_serv in range(3):
                        start_t = max(arr_t, tw_l)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        
                        # Find fastest transit back to preserve next task
                        l_from = -1
                        for lf in [2, 1, 0]:
                            if end_t + (d_from / speed_vals[lf]) <= deadline:
                                l_from = lf
                                break
                        
                        if l_from == -1: continue
                        
                        # Calculate marginal fuel
                        f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                        
                        f_old = 0
                        if p < len(route) or (p == 0 and len(route) > 0):
                            old_l = sol.transit_speeds.get((k, prev_n, next_n), 1)
                            f_old = ps['tugboat_beta'][k] * hp_k * get_dist(prev_n, next_n) * (speed_vals[old_l]**2 / 1000.0)
                        
                        added_fuel = f_to + f_serv + f_from - f_old
                        slack = deadline - (end_t + (d_from / speed_vals[l_from]))
                        
                        # Score: Lower is better (fuel vs slack)
                        score = added_fuel - (slack * 10.0)
                        
                        if best_k_cfg is None or score < best_k_cfg['score']:
                            best_k_cfg = {
                                'score': score, 'k': k, 'p': p, 'added_fuel': added_fuel,
                                'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'arr_t': arr_t, 'slack': slack
                            }
                if best_k_cfg:
                    tug_options.append(best_k_cfg)
        
        # Step 2: Try to form the most efficient team
        tug_options.sort(key=lambda x: x['score'])
        team = []
        curr_hp = 0.0
        for opt in tug_options:
            if any(member['k'] == opt['k'] for member in team): continue
            team.append(opt)
            curr_hp += ps['tugboat_horsepower'][opt['k']]
            if curr_hp >= min_hp: break
            if len(team) >= max_tugs_allowed: break
            
        if curr_hp >= min_hp:
            # Synchronize team
            synced_start = max(max(m['arr_t'] for m in team), tw_l)
            if synced_start <= tw_u:
                # Use the slowest service speed feasible for all
                best_l_serv = 0
                for ls in [0, 1, 2]:
                    possible = True
                    for m in team:
                        end_t = synced_start + (d_serv / speed_vals[ls])
                        next_n = sol.routes[m['k']][m['p']] if m['p'] < len(sol.routes[m['k']]) else num_tasks + 1
                        deadline = sol.task_start_times[next_n] if next_n <= num_tasks else ps['planning_horizon']
                        if end_t + (get_dist(t_id, next_n) / speed_vals[2]) > deadline:
                            possible = False; break
                    if possible:
                        best_l_serv = ls
                    else:
                        break
                
                total_added_fuel = sum(m['added_fuel'] for m in team)
                avg_slack = sum(m['slack'] for m in team) / len(team)
                # Efficiency Ratio: (Penalty Saved) / (Fuel Cost + 1)
                efficiency = 1.0 / (total_added_fuel + 1.0)
                
                task_evals.append({
                    't_id': t_id,
                    'efficiency': efficiency,
                    'team': team,
                    'start_t': synced_start,
                    'l_serv': best_l_serv
                })

    if not task_evals:
        return None, {}

    # Sort by efficiency (highest first)
    task_evals.sort(key=lambda x: x['efficiency'], reverse=True)

    for eval_data in task_evals:
        team = eval_data['team']
        # Determine final transit speeds from task based on synced start and chosen service speed
        l_from_list = []
        l_to_list = []
        for m in team:
            l_to_list.append(m['l_to'])
            end_t = eval_data['start_t'] + (ps['task_service_distance'][eval_data['t_id']-1] / speed_vals[eval_data['l_serv']])
            next_n = sol.routes[m['k']][m['p']] if m['p'] < len(sol.routes[m['k']]) else num_tasks + 1
            deadline = sol.task_start_times[next_n] if next_n <= num_tasks else ps['planning_horizon']
            d_from = get_dist(eval_data['t_id'], next_n)
            
            final_lf = 2
            for lf in [0, 1, 2]:
                if end_t + (d_from / speed_vals[lf]) <= deadline:
                    final_lf = lf
                    break
            l_from_list.append(final_lf)

        op = InsertTaskOperator(
            tugboat_ids=[m['k'] for m in team],
            task_id=eval_data['t_id'],
            positions=[m['p'] for m in team],
            start_time=eval_data['start_t'],
            service_speed=eval_data['l_serv'],
            transit_speeds_to=l_to_list,
            transit_speeds_from=l_from_list
        )
        
        if validate(op.run(sol)):
            return op, {}

    return None, {}