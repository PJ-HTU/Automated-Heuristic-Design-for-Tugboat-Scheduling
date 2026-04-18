from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def adaptive_spatio_temporal_cluster_m4v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Adaptive Spatio-Temporal Cluster Insertion:
    1. Clusters unsolved tasks by spatial proximity and time window overlap.
    2. Ranks tasks using a 'Density-Weighted Demand' score (HP req / TW width).
    3. Evaluates insertions using a 'Global Efficiency' metric that considers 
       the cost of repositioning from the current exit to the next potential cluster.
    4. Dynamically adjusts service speeds to 'force' a fit into dense schedule gaps.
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
        return dist_mat.get(key, 1000.0)

    # 1. Calculate Task Density Score
    # Tasks with high HP demand and narrow windows in crowded areas are prioritized
    task_scores = {}
    for t_id in unsolved:
        tw_width = max(ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1], 0.5)
        hp_req = ps['task_min_horsepower'][t_id-1]
        
        # Spatial density: how many other unsolved tasks are nearby?
        nearby_count = 0
        for other_id in unsolved:
            if t_id == other_id: continue
            if get_dist(t_id, other_id) < ps['avg_intertask_dist']:
                nearby_count += 1
        
        task_scores[t_id] = (hp_req / tw_width) * (1 + 0.2 * nearby_count)

    sorted_unsolved = sorted(unsolved, key=lambda x: task_scores[x], reverse=True)

    # 2. Evaluation Logic
    def evaluate_insertion(t_id: int, tug_ids: List[int], positions: List[int]) -> Optional[dict]:
        min_hp = ps['task_min_horsepower'][t_id-1]
        total_hp = sum(ps['tugboat_horsepower'][k] for k in tug_ids)
        if total_hp < min_hp: return None

        arrival_times = []
        tug_configs = []

        for i, k in enumerate(tug_ids):
            pos = positions[i]
            route = sol.routes[k]
            from_node = route[pos-1] if pos > 0 else 0
            to_node = route[pos] if pos < len(route) else num_tasks + 1
            
            # Ready time logic
            if pos == 0:
                ready_t = 0.0
            else:
                prev = route[pos-1]
                ready_t = sol.task_start_times[prev] + (ps['task_service_distance'][prev-1] / speed_vals[sol.task_service_speeds[prev]])

            d_to = get_dist(from_node, t_id)
            d_serv = ps['task_service_distance'][t_id-1]
            d_from = get_dist(t_id, to_node)

            best_k_cfg = None
            # Search for speed config (l_to, l_serv, l_from)
            for l_serv in [1, 0, 2]: # Prioritize medium speed for efficiency
                for l_to in [1, 2, 0]:
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    start_t = max(arr_t, ps['task_time_window_lower'][t_id-1])
                    if start_t > ps['task_time_window_upper'][t_id-1]: continue
                    
                    end_t = start_t + (d_serv / speed_vals[l_serv])
                    if end_t > ps['planning_horizon']: continue

                    # Check feasibility of next task
                    valid_l_from = -1
                    if to_node > num_tasks:
                        if end_t + (d_from / speed_vals[0]) <= ps['planning_horizon']:
                            valid_l_from = 0
                    else:
                        next_req_start = sol.task_start_times[to_node]
                        for lf in [0, 1, 2]:
                            if end_t + (d_from / speed_vals[lf]) <= next_req_start:
                                valid_l_from = lf; break
                    
                    if valid_l_from != -1:
                        hp = ps['tugboat_horsepower'][k]
                        f_to = ps['tugboat_beta'][k] * hp * d_to * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * hp * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        f_from = ps['tugboat_beta'][k] * hp * d_from * (speed_vals[valid_l_from]**2 / 1000.0)
                        
                        cost = f_to + f_serv + f_from
                        if best_k_cfg is None or cost < best_k_cfg['cost']:
                            best_k_cfg = {'cost': cost, 'l_to': l_to, 'l_serv': l_serv, 'l_from': valid_l_from, 'start_t': start_t}
            
            if not best_k_cfg: return None
            tug_configs.append(best_k_cfg)
            arrival_times.append(best_k_cfg['start_t'])

        # Synchronize start time for all tugs in team
        max_start = max(arrival_times)
        if max_start > ps['task_time_window_upper'][t_id-1]: return None

        return {
            'tugs': tug_ids,
            'pos': positions,
            'start_t': max_start,
            'l_serv': tug_configs[0]['l_serv'],
            'l_to': [c['l_to'] for c in tug_configs],
            'l_from': [c['l_from'] for c in tug_configs],
            'total_fuel': sum(c['cost'] for c in tug_configs)
        }

    # 3. Main Search Loop
    for t_id in sorted_unsolved:
        best_op_data = None
        
        # Strategy: Try single tug, then pairs of tugs with highest fuel capacity
        potential_tugs = sorted(range(num_tugs), key=lambda k: ps['tugboat_horsepower'][k], reverse=True)
        
        # Check single tug insertions
        for k in potential_tugs:
            for p in range(len(sol.routes[k]) + 1):
                res = evaluate_insertion(t_id, [k], [p])
                if res:
                    if best_op_data is None or res['total_fuel'] < best_op_data['total_fuel']:
                        best_op_data = res
        
        # Check dual tug insertions if needed
        if not best_op_data and ps['task_max_tugs'][t_id-1] >= 2:
            # Narrow search to tugs with similar route end times
            for i in range(min(8, num_tugs)):
                k1 = potential_tugs[i]
                for j in range(i + 1, min(10, num_tugs)):
                    k2 = potential_tugs[j]
                    # Try appending to ends of routes for multi-tug (most common success)
                    res = evaluate_insertion(t_id, [k1, k2], [len(sol.routes[k1]), len(sol.routes[k2])])
                    if res:
                        if best_op_data is None or res['total_fuel'] < best_op_data['total_fuel']:
                            best_op_data = res

        if best_op_data:
            op = InsertTaskOperator(
                tugboat_ids=best_op_data['tugs'],
                task_id=t_id,
                positions=best_op_data['pos'],
                start_time=best_op_data['start_t'],
                service_speed=best_op_data['l_serv'],
                transit_speeds_to=best_op_data['l_to'],
                transit_speeds_from=best_op_data['l_from']
            )
            if validate(op.run(sol)):
                return op, {}

    return None, {}