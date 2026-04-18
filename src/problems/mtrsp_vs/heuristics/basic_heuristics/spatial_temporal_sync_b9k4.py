from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_sync_b9k4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Sync Heuristic:
    1. Ranks tasks by a hybrid Spatio-Temporal Urgency (NSTU) metric.
    2. Builds tugboat coalitions by minimizing 'Synchronization Wait Time'.
    3. Dynamically adjusts service speeds based on local task density.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    planning_h = ps['planning_horizon']

    unsolved = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

    def get_tug_status(k: int) -> Tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0
        last_t = route[-1]
        finish_t = sol.task_start_times[last_t] + (ps['task_service_distance'][last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        return last_t, finish_t

    # Calculate Local Task Density for speed decisions
    def get_local_density(task_id: int, radius: float = 10.0) -> int:
        count = 0
        for other in unsolved:
            if other != task_id:
                if get_dist(task_id, other) <= radius:
                    count += 1
        return count

    # 1. Task Prioritization (NSTU)
    task_scores = []
    avg_tw_width = ps.get('avg_tw_width', 5.0)
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        tw_width = tw_u - tw_l
        dist_depot = get_dist(0, t_id)
        
        # Urgency: Tighter windows + earlier windows + distance from depot
        # Normalized by planning horizon and average inter-task distances
        urgency = (tw_width / avg_tw_width) + 2.0 * (tw_l / planning_h) + (dist_depot / 20.0)
        task_scores.append((urgency, t_id))
    
    task_scores.sort() # Process low scores (high urgency) first

    # 2. Candidate Evaluation
    for _, task_id in task_scores[:15]:
        min_hp = ps['task_min_horsepower'][task_id-1]
        max_tugs = ps['task_max_tugs'][task_id-1]
        tw_l = ps['task_time_window_lower'][task_id-1]
        tw_u = ps['task_time_window_upper'][task_id-1]
        d_serv = ps['task_service_distance'][task_id-1]
        
        # Evaluate all tugboats for this task
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_status(k)
            d_to = get_dist(last_node, task_id)
            
            # Check feasibility even at max speed
            earliest_arr = ready_t + (d_to / speed_vals[2])
            if earliest_arr <= tw_u:
                tug_options.append({
                    'k': k,
                    'ready_t': ready_t,
                    'dist_to': d_to,
                    'hp': ps['tugboat_horsepower'][k],
                    'last_node': last_node
                })
        
        if not tug_options:
            continue

        # Sort tugboats by arrival time at medium speed to minimize synchronization gap
        tug_options.sort(key=lambda x: x['ready_t'] + (x['dist_to'] / speed_vals[1]))

        # Try to form a coalition
        selected_tugs = []
        curr_hp = 0.0
        for opt in tug_options:
            selected_tugs.append(opt)
            curr_hp += opt['hp']
            if curr_hp >= min_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        if curr_hp < min_hp:
            continue

        # 3. Speed and Timing Optimization
        # If density is high, we use faster service speed to free up tugs
        density = get_local_density(task_id)
        preferred_l_serv = 2 if density >= 3 else (1 if density >= 1 else 0)
        
        best_cfg = None
        # Iterate service speeds starting from preferred down to 0
        for l_serv in sorted(range(3), key=lambda x: abs(x - preferred_l_serv)):
            dur_serv = d_serv / speed_vals[l_serv]
            
            # Find slowest feasible transit speed for the coalition
            for l_to in range(3):
                max_arr = 0.0
                for tug in selected_tugs:
                    arr = tug['ready_t'] + (tug['dist_to'] / speed_vals[l_to])
                    max_arr = max(max_arr, arr)
                
                start_t = max(max_arr, tw_l)
                if start_t <= tw_u and start_t + dur_serv <= planning_h:
                    # Valid configuration found
                    tug_ids = [t['k'] for t in selected_tugs]
                    op = InsertTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=task_id,
                        positions=[len(sol.routes[tid]) for tid in tug_ids],
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(tug_ids),
                        transit_speeds_from=[1] * len(tug_ids) # Return at medium
                    )
                    
                    if validate(op.run(sol)):
                        return op, {}
                    break # Try next l_serv if this l_to failed validation

    return None, {}