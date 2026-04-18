from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_regret_x8v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Regret Heuristic:
    1. Uses a TFE (Temporal-Fuel Efficiency) index to rank task urgency.
    2. Employs a 'Cluster-to-Task' matching for multi-tug requirements.
    3. Evaluates insertions based on the 'displacement cost' - the fuel spent relative to 
       the task's geographical centrality in the remaining problem space.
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

    # Calculate tugboat availability
    tug_status = []
    for k in range(num_tugs):
        route = sol.routes[k]
        if not route:
            last_node, ready_t = 0, 0.0
        else:
            last_node = route[-1]
            l_s = sol.task_service_speeds[last_node]
            ready_t = sol.task_start_times[last_node] + (ps['task_service_distance'][last_node-1] / speed_vals[l_s])
        tug_status.append({'id': k, 'node': last_node, 'time': ready_t, 'hp': ps['tugboat_horsepower'][k]})

    # Task Ranking: Temporal-Fuel Efficiency Index
    task_scores = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        min_hp = ps['task_min_horsepower'][t_id-1]
        
        # Urgency: inverse of window width + proximity to planning horizon start
        urgency = 1.0 / ((tw_u - tw_l) / ps['planning_horizon'] + 0.1)
        urgency += (ps['planning_horizon'] - tw_l) / ps['planning_horizon']
        
        # Power demand weight
        hp_weight = min_hp / (sum(ps['tugboat_horsepower']) / num_tugs)
        
        task_scores.append({'id': t_id, 'score': urgency * (1.0 + 0.2 * hp_weight)})

    task_scores.sort(key=lambda x: x['score'], reverse=True)
    
    # Try to insert top tasks
    for task_meta in task_scores[:8]:
        t_id = task_meta['id']
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]

        # Find feasible tug combinations
        feasible_tugs = []
        for ts in tug_status:
            d_to = get_dist(ts['node'], t_id)
            # Earliest arrival at fast speed
            earliest_arr = ts['time'] + (d_to / speed_vals[2])
            if earliest_arr <= tw_u:
                feasible_tugs.append({**ts, 'd_to': d_to})
        
        if not feasible_tugs: continue

        # Sort feasible tugs by arrival time at medium speed to minimize waiting/fuel
        feasible_tugs.sort(key=lambda x: x['time'] + (x['d_to'] / speed_vals[1]))
        
        # Selection: Greedy HP coverage
        selected = []
        current_hp = 0
        for ft in feasible_tugs:
            selected.append(ft)
            current_hp += ft['hp']
            if current_hp >= min_hp: break
            if len(selected) >= max_tugs: break
        
        if current_hp < min_hp: continue

        # Speed and Time Optimization
        best_op = None
        min_fuel = float('inf')
        
        # Test Speed Levels (Favoring Medium for balance)
        for l_to in [1, 0, 2]:
            for l_serv in [1, 0, 2]:
                # Calculate sync start time
                max_arr = 0.0
                for s_tug in selected:
                    arr = s_tug['time'] + (s_tug['d_to'] / speed_vals[l_to])
                    max_arr = max(max_arr, arr)
                
                start_t = max(max_arr, tw_l)
                if start_t > tw_u: continue
                
                # Check horizon
                if start_t + (d_serv / speed_vals[l_serv]) > ps['planning_horizon']:
                    continue
                
                # Calculate Fuel
                total_f = 0.0
                for s_tug in selected:
                    k = s_tug['id']
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * s_tug['d_to'] * (speed_vals[l_to]**2 / 1000.0)
                    f_sv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    total_f += (f_to + f_sv)
                
                if total_f < min_fuel:
                    t_ids = [s['id'] for s in selected]
                    op = InsertTaskOperator(
                        tugboat_ids=t_ids,
                        task_id=t_id,
                        positions=[len(sol.routes[k]) for k in t_ids],
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(t_ids),
                        transit_speeds_from=[1] * len(t_ids)
                    )
                    if validate(op.run(sol)):
                        min_fuel = total_f
                        best_op = op
        
        if best_op:
            return best_op, {}

    return None, {}