from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_sync_b9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Synchronization Heuristic:
    Focuses on 'bottleneck' tasks by calculating a density-based urgency score.
    It optimizes multi-tug synchronization by finding the 'Efficient Frontier' 
    between fuel consumption and time-window consumption.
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
        return dist_mat.get(key, 1e5)

    def get_tug_state(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0
        last_t = route[-1]
        finish_t = sol.task_start_times[last_t] + (ps['task_service_distance'][last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        return last_t, finish_t

    # 1. Calculate Spatiotemporal Urgency
    task_scores = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        hp_req = ps['task_min_horsepower'][t_id-1]
        
        # Distance from fleet 'center of gravity'
        fleet_dists = []
        for k in range(num_tugs):
            last_node, _ = get_tug_state(k)
            fleet_dists.append(get_dist(last_node, t_id))
        
        avg_fleet_dist = sum(fleet_dists) / num_tugs
        tw_width = max(tw_u - tw_l, 0.5)
        
        # Urgency: High HP demand + Tight TW + Far from fleet (hard to reach)
        urgency = (hp_req / sum(ps['tugboat_horsepower']) * 10) + (1.0 / (tw_width / ps['planning_horizon'])) + (avg_fleet_dist / 50.0)
        task_scores.append((urgency, t_id))

    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 2. Evaluate best team for top urgent tasks
    for _, t_id in task_scores[:10]:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs = ps['task_max_tugs'][t_id-1]
        
        # Find feasible tugs and their arrival times at different speeds
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_state(k)
            d_to = get_dist(last_node, t_id)
            
            # Check feasibility at max speed
            earliest_arr = ready_t + (d_to / speed_vals[2])
            if earliest_arr <= ps['task_time_window_upper'][t_id-1]:
                tug_options.append({
                    'id': k,
                    'ready': ready_t,
                    'dist': d_to,
                    'hp': ps['tugboat_horsepower'][k],
                    'earliest': earliest_arr
                })
        
        # Try to build a team
        tug_options.sort(key=lambda x: x['earliest'])
        
        team = []
        current_hp = 0.0
        for opt in tug_options:
            team.append(opt)
            current_hp += opt['hp']
            if current_hp >= min_hp:
                break
            if len(team) >= max_tugs:
                break
                
        if current_hp < min_hp:
            continue

        # 3. Synchronize team and optimize speeds
        target_start = max(max(o['earliest'] for o in team), ps['task_time_window_lower'][t_id-1])
        
        # Optimization: Find slowest possible transit and service speeds
        # Transit speeds calculation
        transit_speeds = []
        for o in team:
            best_l = 2
            for l in [0, 1]:
                if o['ready'] + (o['dist'] / speed_vals[l]) <= target_start:
                    best_l = l
                    break
            transit_speeds.append(best_l)
            
        # Service speed calculation
        d_serv = ps['task_service_distance'][t_id-1]
        best_l_serv = 2
        for l in [0, 1]:
            if target_start + (d_serv / speed_vals[l]) <= ps['planning_horizon']:
                best_l_serv = l
                break
        
        # Create Operator
        tug_ids = [o['id'] for o in team]
        op = InsertTaskOperator(
            tugboat_ids=tug_ids,
            task_id=t_id,
            positions=[len(sol.routes[tid]) for tid in tug_ids],
            start_time=target_start,
            service_speed=best_l_serv,
            transit_speeds_to=transit_speeds,
            transit_speeds_from=[0] * len(team) # Return to depot/next at slow speed initially
        )
        
        if validate(op.run(sol)):
            return op, {}

    return None, {}