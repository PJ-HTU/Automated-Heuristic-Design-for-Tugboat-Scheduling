from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_hp_balancing_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal HP Balancing Heuristic:
    1. Scores tasks based on HP-Efficiency: Matching task demand to the closest available tugboat capacity.
    2. Uses a 'Global Bottleneck' priority: Combines TW tightness with the distance from the depot.
    3. Multi-speed optimization with a focus on 'Transit-to-Depot' feasibility.
    4. Evaluates insertion at all positions, not just the end of routes.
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

    # 1. Calculate Task Priority using a 'Bottleneck' logic
    # Tasks far from depot with tight windows are the hardest to schedule later.
    task_scores = []
    for t_id in unsolved:
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        dist_center = (get_dist(0, t_id) + get_dist(t_id, num_tasks + 1)) / 2.0
        # Priority: Lower width and higher distance from depot increase priority
        priority = (1.0 / (tw_width + 0.1)) * 5.0 + (dist_center / 50.0)
        task_scores.append((priority, t_id))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 2. Evaluate candidates
    for _, task_id in task_scores[:10]:
        min_hp = ps['task_min_horsepower'][task_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][task_id - 1]
        
        candidates = []
        
        # Check potential tugboats
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            # HP Efficiency: Prefer tugboats whose HP is close to min_hp (if single)
            # or contributes significantly without massive overkill.
            hp_efficiency = 1.0 - abs(hp_k - min_hp) / max(hp_k, min_hp)
            
            for pos in range(len(sol.routes[k]) + 1):
                # Quick temporal check
                prev_node = sol.routes[k][pos-1] if pos > 0 else 0
                next_node = sol.routes[k][pos] if pos < len(sol.routes[k]) else num_tasks + 1
                
                # Estimate arrival time at task_id
                if pos == 0:
                    ready_t = 0.0
                else:
                    prev_t = sol.task_start_times[prev_node]
                    prev_serv_d = ps['task_service_distance'][prev_node-1]
                    prev_serv_v = speed_vals[sol.task_service_speeds[prev_node]]
                    ready_t = prev_t + (prev_serv_d / prev_serv_v)
                
                dist_to = get_dist(prev_node, task_id)
                # Try medium speed (level 1) for estimation
                est_arr = ready_t + (dist_to / speed_vals[1])
                
                if est_arr > ps['task_time_window_upper'][task_id-1]:
                    continue
                
                # If potentially feasible, evaluate all speeds
                best_speed_cfg = None
                for l_to in range(3):
                    arr_t = ready_t + (dist_to / speed_vals[l_to])
                    start_t = max(arr_t, ps['task_time_window_lower'][task_id-1])
                    if start_t > ps['task_time_window_upper'][task_id-1]: continue
                    
                    for l_serv in range(3):
                        end_t = start_t + (ps['task_service_distance'][task_id-1] / speed_vals[l_serv])
                        if end_t > ps['planning_horizon']: continue
                        
                        # Look-ahead for next node
                        dist_next = get_dist(task_id, next_node)
                        l_from = 0
                        feasible_next = False
                        if next_node > num_tasks: # Depot
                            if end_t + (dist_next / speed_vals[0]) <= ps['planning_horizon']:
                                l_from = 0
                                feasible_next = True
                        else: # Another task
                            next_start = sol.task_start_times[next_node]
                            for lf in [0, 1, 2]:
                                if end_t + (dist_next / speed_vals[lf]) <= next_start:
                                    l_from = lf
                                    feasible_next = True
                                    break
                        
                        if not feasible_next: continue
                        
                        # Cost calculation (Fuel + HP Efficiency Penalty)
                        f_to = ps['tugboat_beta'][k] * hp_k * dist_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * hp_k * ps['task_service_distance'][task_id-1] * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * hp_k * dist_next * (speed_vals[l_from]**2 / 1000.0)
                        
                        total_f = f_to + f_serv + f_from
                        score = total_f * (2.0 - hp_efficiency) # Penalize HP mismatch
                        
                        if best_speed_cfg is None or score < best_speed_cfg['score']:
                            best_speed_cfg = {
                                'score': score, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'start_t': start_t
                            }
                
                if best_speed_cfg:
                    candidates.append({
                        'tug_id': k, 'pos': pos, 'hp': hp_k, 'cfg': best_speed_cfg
                    })
        
        # 3. Try to satisfy HP requirement (Single or Multi-tug)
        candidates.sort(key=lambda x: x['cfg']['score'])
        
        # Option A: Best single tug
        for cand in candidates:
            if cand['hp'] >= min_hp:
                op = InsertTaskOperator(
                    tugboat_ids=[cand['tug_id']],
                    task_id=task_id,
                    positions=[cand['pos']],
                    start_time=cand['cfg']['start_t'],
                    service_speed=cand['cfg']['l_serv'],
                    transit_speeds_to=[cand['cfg']['l_to']],
                    transit_speeds_from=[cand['cfg']['l_from']]
                )
                if validate(op.run(sol)):
                    return op, {}
        
        # Option B: Multi-tug (simplified to pair-wise for efficiency)
        if max_tugs_allowed >= 2:
            for i in range(len(candidates)):
                for j in range(i + 1, len(candidates)):
                    c1, c2 = candidates[i], candidates[j]
                    if c1['tug_id'] == c2['tug_id']: continue
                    if c1['hp'] + c2['hp'] >= min_hp:
                        sync_start = max(c1['cfg']['start_t'], c2['cfg']['start_t'])
                        if sync_start <= ps['task_time_window_upper'][task_id-1]:
                            op = InsertTaskOperator(
                                tugboat_ids=[c1['tug_id'], c2['tug_id']],
                                task_id=task_id,
                                positions=[c1['pos'], c2['pos']],
                                start_time=sync_start,
                                service_speed=c1['cfg']['l_serv'],
                                transit_speeds_to=[c1['cfg']['l_to'], c2['cfg']['l_to']],
                                transit_speeds_from=[c1['cfg']['l_from'], c2['cfg']['l_from']]
                            )
                            if validate(op.run(sol)):
                                return op, {}

    return None, {}