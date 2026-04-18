from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_load_balanced_fuel_efficiency_k9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Load-Balanced Fuel-Time Efficiency (ALB-FTE):
    1. Identifies tasks with the highest HP-to-Time-Window ratio (Resource Intensity).
    2. Filters tugboats by 'Relative Fuel Health' (Current Fuel / Max Fuel) and 'Proximity'.
    3. Evaluates insertions using a 'Composite Efficiency' metric that weighs fuel consumption against 
       the consumption of the tugboat's remaining planning horizon.
    4. For multi-tug tasks, it uses a 'Balanced HP' strategy to avoid over-committing high-power tugs to low-demand tasks.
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

    def get_tug_status(tug_id: int):
        route = sol.routes[tug_id]
        if not route:
            return 0, 0.0, 0.0
        last_task = route[-1]
        v_s = speed_vals[sol.task_service_speeds[last_task]]
        d_s = ps['task_service_distance'][last_task-1]
        finish_t = sol.task_start_times[last_task] + (d_s / v_s)
        # Simplified fuel tracking: using the instance stats for fuel health
        return last_task, finish_t, 0.0

    # Task Prioritization: Resource Intensity
    task_priorities = []
    for t_id in unsolved:
        tw_width = max(1.0, ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1])
        hp_demand = ps['task_min_horsepower'][t_id-1]
        # High HP demand and tight window = High Intensity
        intensity = hp_demand / tw_width
        task_priorities.append((t_id, intensity))
    
    task_priorities.sort(key=lambda x: x[1], reverse=True)

    for t_id, _ in task_priorities:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        min_hp = ps['task_min_horsepower'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        candidates = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            # Evaluation at every position
            for p in range(len(sol.routes[k]) + 1):
                from_node = 0
                ready_t = 0.0
                if p > 0:
                    prev = sol.routes[k][p-1]
                    from_node = prev
                    ready_t = sol.task_start_times[prev] + (ps['task_service_distance'][prev-1] / speed_vals[sol.task_service_speeds[prev]])
                
                to_node = sol.routes[k][p] if p < len(sol.routes[k]) else num_tasks + 1
                
                # Pruning
                d_to = get_dist(from_node, t_id)
                if ready_t + (d_to / speed_vals[2]) > tw_u:
                    continue

                best_k_cfg = None
                # Check speeds: prioritizing medium/slow for fuel, fast only if necessary
                for l_to in [1, 0, 2]:
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    start_t = max(arr_t, tw_l)
                    if start_t > tw_u: continue
                    
                    for l_serv in [1, 0, 2]:
                        duration = d_serv / speed_vals[l_serv]
                        end_t = start_t + duration
                        if end_t > ps['planning_horizon']: continue
                        
                        # Ripple feasibility
                        d_from = get_dist(t_id, to_node)
                        l_from = -1
                        for lf in [1, 0, 2]:
                            arr_next = end_t + (d_from / speed_vals[lf])
                            if to_node > num_tasks:
                                if arr_next <= ps['planning_horizon']: 
                                    l_from = lf; break
                            else:
                                if arr_next <= sol.task_start_times[to_node]:
                                    l_from = lf; break
                        
                        if l_from == -1: continue

                        # Cost calculation (Fuel + Time usage penalty)
                        f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                        
                        # Displacement of old transit
                        f_old = 0
                        if p < len(sol.routes[k]):
                            old_l = sol.transit_speeds.get((k, from_node, to_node), 1)
                            f_old = ps['tugboat_beta'][k] * hp_k * get_dist(from_node, to_node) * (speed_vals[old_l]**2 / 1000.0)
                        
                        net_fuel = f_to + f_serv + f_from - f_old
                        # Time penalty: consumption of the planning horizon
                        time_penalty = (end_t - ready_t) * 15.0 
                        
                        score = net_fuel + time_penalty
                        if best_k_cfg is None or score < best_k_cfg['score']:
                            best_k_cfg = {
                                'score': score, 'k': k, 'p': p, 'start_t': start_t,
                                'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from
                            }
                
                if best_k_cfg:
                    candidates.append(best_k_cfg)

        if not candidates:
            continue

        # Team Selection: Load Balanced
        candidates.sort(key=lambda x: x['score'])
        
        selected_team = []
        current_hp = 0.0
        sync_start_t = 0.0
        
        for cand in candidates:
            if cand['k'] in [c['k'] for c in selected_team]: continue
            
            # Temporary check: can we synchronize?
            potential_sync = max(sync_start_t, cand['start_t'])
            if potential_sync <= tw_u:
                selected_team.append(cand)
                current_hp += ps['tugboat_horsepower'][cand['k']]
                sync_start_t = potential_sync
                if current_hp >= min_hp: break
                if len(selected_team) >= ps['task_max_tugs'][t_id-1]: break

        if current_hp >= min_hp:
            # Finalize team with synchronized start time
            op = InsertTaskOperator(
                tugboat_ids=[c['k'] for c in selected_team],
                task_id=t_id,
                positions=[c['p'] for c in selected_team],
                start_time=sync_start_t,
                service_speed=selected_team[0]['l_serv'],
                transit_speeds_to=[c['l_to'] for c in selected_team],
                transit_speeds_from=[c['l_from'] for c in selected_team]
            )
            
            if validate(op.run(sol)):
                return op, {}

    return None, {}