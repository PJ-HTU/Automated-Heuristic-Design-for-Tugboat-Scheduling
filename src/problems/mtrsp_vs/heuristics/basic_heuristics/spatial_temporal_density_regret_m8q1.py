from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_density_regret_m8q1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Density Regret Heuristic:
    Identifies tasks in high-contention time/space windows and uses a 
    Pareto-optimal tug selection (Distance vs HP) to preserve fleet flexibility.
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

    def get_tug_status(k: int) -> Tuple[int, float, int]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0, 0
        last_t = route[-1]
        finish_t = sol.task_start_times[last_t] + (ps['task_service_distance'][last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        return last_t, finish_t, len(route)

    # Calculate Spatial-Temporal Density for unsolved tasks
    # High density = many tasks competing for the same time window and area
    task_scores = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        tw_mid = (tw_l + tw_u) / 2
        
        contention = 0
        for other_id in unsolved:
            if t_id == other_id: continue
            # Check overlap in time windows
            o_l = ps['task_time_window_lower'][other_id-1]
            o_u = ps['task_time_window_upper'][other_id-1]
            if max(tw_l, o_l) <= min(tw_u, o_u):
                # Check spatial proximity
                d = get_dist(t_id, other_id)
                if d < ps.get('avg_intertask_dist', 10.0) * 1.5:
                    contention += 1
        
        # Priority: Early deadline, high contention, and high HP requirement
        hp_req = ps['task_min_horsepower'][t_id-1]
        priority = (contention * 1.5) - tw_u + (hp_req / 1000.0)
        task_scores.append((priority, t_id))

    task_scores.sort(key=lambda x: x[0], reverse=True)

    # Evaluate best 5 high-priority tasks
    for _, task_id in task_scores[:8]:
        min_hp = ps['task_min_horsepower'][task_id-1]
        max_tugs_allowed = ps['task_max_tugs'][task_id-1]
        tw_l = ps['task_time_window_lower'][task_id-1]
        tw_u = ps['task_time_window_upper'][task_id-1]
        d_serv = ps['task_service_distance'][task_id-1]

        # Find candidate tugs and their "Access Cost"
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t, pos = get_tug_status(k)
            dist_to = get_dist(last_node, task_id)
            
            # Check feasibility at max speed
            earliest_arr = ready_t + (dist_to / speed_vals[2])
            if earliest_arr <= tw_u:
                # Score tug by HP fit (don't waste big tugs on small tasks) and distance
                hp_waste = ps['tugboat_horsepower'][k] / min_hp if ps['tugboat_horsepower'][k] >= min_hp else 2.0
                access_score = (dist_to / speed_vals[1]) + (hp_waste * 2.0)
                tug_candidates.append({
                    'id': k, 'ready': ready_t, 'dist': dist_to, 'pos': pos, 
                    'last': last_node, 'hp': ps['tugboat_horsepower'][k], 'score': access_score
                })
        
        if not tug_candidates: continue
        tug_candidates.sort(key=lambda x: x['score'])

        # Try to form a team (Single or Multi)
        potential_teams = []
        # Case A: Single Tug
        for cand in tug_candidates:
            if cand['hp'] >= min_hp:
                potential_teams.append([cand])
                if len(potential_teams) > 3: break
        
        # Case B: Multi-Tug (if needed or if single is too far)
        if max_tugs_allowed > 1:
            for i in range(min(len(tug_candidates), 5)):
                for j in range(i+1, min(len(tug_candidates), 6)):
                    if tug_candidates[i]['hp'] + tug_candidates[j]['hp'] >= min_hp:
                        potential_teams.append([tug_candidates[i], tug_candidates[j]])
        
        for team in potential_teams:
            # Optimize speed for this team
            best_team_cfg = None
            for l_serv in [1, 0, 2]: # Try medium, then slow (fuel), then fast
                # Determine earliest synchronized start
                max_ready = 0.0
                for member in team:
                    # Choose transit speed: slowest that meets TW, or medium
                    chosen_l_to = 1
                    for l_to in [0, 1, 2]:
                        if member['ready'] + (member['dist'] / speed_vals[l_to]) <= tw_u:
                            chosen_l_to = l_to
                            break
                    arrival = member['ready'] + (member['dist'] / speed_vals[chosen_l_to])
                    max_ready = max(max_ready, arrival)
                
                start_t = max(max_ready, tw_l)
                if start_t > tw_u: continue
                if start_t + (d_serv / speed_vals[l_serv]) > ps['planning_horizon']: continue
                
                # If feasible, create operator
                t_ids = [m['id'] for m in team]
                t_pos = [m['pos'] for m in team]
                t_to_speeds = []
                for m in team:
                    # Re-calc specific transit speed for sync
                    l_sync = 1
                    for ls in [0, 1, 2]:
                        if m['ready'] + (m['dist'] / speed_vals[ls]) <= start_t:
                            l_sync = ls
                            break
                    t_to_speeds.append(l_sync)

                op = InsertTaskOperator(
                    tugboat_ids=t_ids,
                    task_id=task_id,
                    positions=t_pos,
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=t_to_speeds,
                    transit_speeds_from=[1] * len(team)
                )
                
                if validate(op.run(sol)):
                    return op, {}
                    
    return None, {}