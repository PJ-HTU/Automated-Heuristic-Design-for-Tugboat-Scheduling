from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def balanced_bottleneck_sync_v4r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Collaborative Bottleneck-Aware Insertion Heuristic:
    1. Identifies tasks with high HP demand and narrow windows as bottlenecks.
    2. For each task, evaluates all tugboats across all insertion positions.
    3. Synchronizes arrival times across the team to find the earliest feasible start.
    4. Selects the team based on a Marginal Fuel-to-HP Utility ratio.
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
        return dist_mat.get(key, 1e6)

    # 1. Calculate contemporary task priorities (Bottleneck Score)
    task_priorities = []
    for t_id in unsolved:
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        hp_req = ps['task_min_horsepower'][t_id-1]
        # Priority: High HP demand + Tight Window
        # Normalized by average HP to keep scales comparable
        hp_factor = hp_req / (sum(ps['tugboat_horsepower']) / num_tugs)
        tw_factor = 1.0 / (tw_width + 0.1)
        bottleneck_score = hp_factor * 2.0 + tw_factor * 5.0
        task_priorities.append((t_id, bottleneck_score))
    
    task_priorities.sort(key=lambda x: x[1], reverse=True)

    # 2. Evaluate insertion for tasks following priority
    for t_id, _ in task_priorities:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]

        tug_candidates = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            fuel_cap = ps['tugboat_fuel_capacity'][k]
            alpha_k = ps['tugboat_alpha'][k]
            beta_k = ps['tugboat_beta'][k]
            
            # Current route context
            route = sol.routes[k]
            
            for p in range(len(route) + 1):
                # Preceding node
                if p == 0:
                    prev_node, ready_t = 0, 0.0
                else:
                    prev_task = route[p-1]
                    prev_node = prev_task
                    ready_t = sol.task_start_times[prev_task] + (ps['task_service_distance'][prev_task-1] / speed_vals[sol.task_service_speeds[prev_task]])
                
                # Succeeding node
                next_node = route[p] if p < len(route) else num_tasks + 1
                next_start = sol.task_start_times[next_node] if next_node <= num_tasks else horizon

                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                d_orig = get_dist(prev_node, next_node)

                # Evaluate best speed combo for this specific tug-position
                best_k_cost = float('inf')
                best_k_cfg = None

                for l_to in range(3): # Transit speed to task
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    for l_serv in range(3): # Service speed
                        start_t = max(arr_t, tw_l)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t > horizon: continue
                        
                        for l_from in range(3): # Transit speed from task
                            if end_t + (d_from / speed_vals[l_from]) > next_start: continue
                            
                            # Calculate marginal fuel
                            f_to = beta_k * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                            f_serv = alpha_k * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                            f_from = beta_k * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                            
                            l_orig = sol.transit_speeds.get((k, prev_node, next_node), 1)
                            f_orig = beta_k * hp_k * d_orig * (speed_vals[l_orig]**2 / 1000.0)
                            
                            added_fuel = f_to + f_serv + f_from - f_orig
                            
                            if added_fuel < best_k_cost:
                                best_k_cost = added_fuel
                                best_k_cfg = {
                                    'k': k, 'pos': p, 'cost': added_fuel, 'hp': hp_k,
                                    'start_t': start_t, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from
                                }
                
                if best_k_cfg:
                    tug_candidates.append(best_k_cfg)

        if not tug_candidates:
            continue

        # 3. Team Selection: Find the most "Utility Efficient" set (HP/Cost)
        # Sort by cost-to-HP ratio
        tug_candidates.sort(key=lambda x: x['cost'] / (x['hp'] + 1e-6))
        
        selected_team = []
        current_hp = 0.0
        
        for cand in tug_candidates:
            # Avoid duplicate tugboats
            if any(m['k'] == cand['k'] for m in selected_team):
                continue
            
            selected_team.append(cand)
            current_hp += cand['hp']
            
            if current_hp >= min_hp:
                if len(selected_team) <= max_tugs:
                    # Sync the team: service speed must be same, start time must be max of arrivals
                    sync_start_t = max(m['start_t'] for m in selected_team)
                    sync_l_serv = max(m['l_serv'] for m in selected_team)
                    
                    # Double check time feasibility for all after synchronization
                    valid_sync = True
                    for m in selected_team:
                        end_t = sync_start_t + (d_serv / speed_vals[sync_l_serv])
                        next_n = route[m['pos']] if m['pos'] < len(sol.routes[m['k']]) else num_tasks + 1
                        next_s = sol.task_start_times[next_n] if next_n <= num_tasks else horizon
                        if end_t + (get_dist(t_id, next_n) / speed_vals[m['l_from']]) > next_s:
                            valid_sync = False
                            break
                    
                    if valid_sync:
                        op = InsertTaskOperator(
                            tugboat_ids=[m['k'] for m in selected_team],
                            task_id=t_id,
                            positions=[m['pos'] for m in selected_team],
                            start_time=sync_start_t,
                            service_speed=sync_l_serv,
                            transit_speeds_to=[m['l_to'] for m in selected_team],
                            transit_speeds_from=[m['l_from'] for m in selected_team]
                        )
                        try:
                            if validate(op.run(sol)):
                                return op, {}
                        except:
                            pass
                break # Move to next task if this team didn't work

    return None, {}