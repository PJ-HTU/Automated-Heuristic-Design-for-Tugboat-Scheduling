from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union
import math

def spatial_temporal_efficiency_x8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Efficiency Heuristic (STEH):
    1. Identifies bottleneck tasks using a combined spatial isolation and TW tightness metric.
    2. Uses an 'Opportunity Cost' metric for tugboat selection.
    3. Optimizes return-to-depot speeds dynamically.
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

    # 1. Calculate Spatial Isolation for unsolved tasks
    isolation_scores = {}
    for t_id in unsolved:
        dists = []
        for other in range(1, num_tasks + 1):
            if t_id == other: continue
            dists.append(get_dist(t_id, other))
        isolation_scores[t_id] = sum(sorted(dists)[:3]) / 3.0 if dists else 0.0

    # 2. Task Ranking: Bottleneck Score
    task_rankings = []
    for t_id in unsolved:
        idx = t_id - 1
        tw_width = ps['task_time_window_upper'][idx] - ps['task_time_window_lower'][idx]
        hp_req = ps['task_min_horsepower'][idx]
        # Bottleneck = (Isolation / AvgDist) + (HP / MaxHP) - (TW_Width / Horizon)
        bottleneck_score = (isolation_scores[t_id] / (ps.get('avg_intertask_dist', 10.0) + 1)) \
                           + (hp_req / max(ps['tugboat_horsepower'])) \
                           - (tw_width / ps['planning_horizon'])
        task_rankings.append((bottleneck_score, t_id))
    
    task_rankings.sort(key=lambda x: x[0], reverse=True)

    # 3. Evaluate candidates
    for _, task_id in task_rankings[:8]:
        idx = task_id - 1
        min_hp = ps['task_min_horsepower'][idx]
        max_tugs = ps['task_max_tugs'][idx]
        
        # Determine tugboat readiness
        tug_status = []
        for k in range(num_tugs):
            route = sol.routes[k]
            last_node = route[-1] if route else 0
            if route:
                prev_t = route[-1]
                ready_t = sol.task_start_times[prev_t] + (ps['task_service_distance'][prev_t-1] / speed_vals[sol.task_service_speeds[prev_t]])
            else:
                ready_t = 0.0
            
            dist_to = get_dist(last_node, task_id)
            # Opportunity cost: weighted distance and HP mismatch
            hp_mismatch = max(0, ps['tugboat_horsepower'][k] - min_hp) / ps['tugboat_horsepower'][k]
            score = (dist_to * 1.5) + (ready_t * 2.0) + (hp_mismatch * 10.0)
            tug_status.append({'id': k, 'ready_t': ready_t, 'last_node': last_node, 'dist_to': dist_to, 'score': score})
        
        tug_status.sort(key=lambda x: x['score'])

        # Try to form a team (from 1 to max_tugs)
        for team_size in range(1, max_tugs + 1):
            candidates = tug_status[:team_size]
            if sum(ps['tugboat_horsepower'][c['id']] for c in candidates) < min_hp:
                continue
            
            # Evaluate speed levels
            best_op = None
            min_op_fuel = float('inf')
            
            # Optimization: Try medium service speed first, then slow for fuel, then fast for feasibility
            for l_serv in [1, 0, 2]:
                t_serv = ps['task_service_distance'][idx] / speed_vals[l_serv]
                
                # Try transit speeds
                for l_to in [1, 2, 0]:
                    arrival_times = [c['ready_t'] + (c['dist_to'] / speed_vals[l_to]) for c in candidates]
                    start_t = max(max(arrival_times), ps['task_time_window_lower'][idx])
                    
                    if start_t > ps['task_time_window_upper'][idx]: continue
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    # Calculate Fuel
                    total_fuel = 0
                    valid_team = True
                    for c in candidates:
                        k = c['id']
                        f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * c['dist_to'] * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * ps['task_service_distance'][idx] * (speed_vals[l_serv]**2 / 1000.0)
                        # Estimate return to depot fuel (slow)
                        d_back = get_dist(task_id, num_tasks + 1)
                        f_back = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_back * (speed_vals[0]**2 / 1000.0)
                        
                        total_fuel += (f_to + f_serv)
                        # Simple fuel check
                        if f_to + f_serv + f_back > ps['tugboat_fuel_capacity'][k]:
                            valid_team = False
                            break
                    
                    if not valid_team: continue
                    
                    if total_fuel < min_op_fuel:
                        op = InsertTaskOperator(
                            tugboat_ids=[c['id'] for c in candidates],
                            task_id=task_id,
                            positions=[len(sol.routes[c['id']]) for c in candidates],
                            start_time=start_t,
                            service_speed=l_serv,
                            transit_speeds_to=[l_to] * len(candidates),
                            transit_speeds_from=[0] * len(candidates)
                        )
                        if validate(op.run(sol)):
                            min_op_fuel = total_fuel
                            best_op = op
                
                if best_op: # Found a feasible configuration for this team size
                    return best_op, {}

    return None, {}