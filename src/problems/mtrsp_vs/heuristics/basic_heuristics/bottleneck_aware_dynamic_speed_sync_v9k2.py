from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def bottleneck_aware_dynamic_speed_sync_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Bottleneck-Aware Dynamic Speed Sync (BADSS):
    1. Identifies 'Bottleneck Tasks' based on the intersection of HP requirements and 
       the number of tugboats that can physically reach the task window.
    2. Uses a dynamic speed selection strategy that finds the most fuel-efficient 
       (slowest) speed levels for both 'transit-to' and 'transit-from' segments.
    3. Implements a collaborative team-building logic that prioritizes tugboats with 
       the best HP/Fuel-Coefficient ratio.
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

    # 1. Identify Bottleneck Tasks
    task_bottleneck_scores = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        
        # Count tugs that can reach this task from depot at max speed within TW
        compatible_tugs = 0
        for k in range(num_tugs):
            if ps['tugboat_horsepower'][k] >= min_hp * 0.4: # Potential contributor
                min_transit_time = get_dist(0, t_id) / speed_vals[2]
                if min_transit_time <= tw_u:
                    compatible_tugs += 1
        
        # Score: High HP requirement and Low compatibility = High Priority
        # Also factor in TW tightness
        tightness = 1.0 / (tw_u - tw_l + 0.1)
        score = (min_hp / (compatible_tugs + 1)) * tightness
        task_bottleneck_scores.append((score, t_id))
    
    task_bottleneck_scores.sort(key=lambda x: x[0], reverse=True)

    # 2. Process tasks
    for _, t_id in task_bottleneck_scores:
        min_hp = ps['task_min_horsepower'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        max_tugs_allowed = ps['task_max_tugs'][t_id-1]

        tug_candidates = []
        for k in range(num_tugs):
            route = sol.routes[k]
            hp_k = ps['tugboat_horsepower'][k]
            # Efficiency metric: HP per unit of fuel coefficient
            hp_efficiency = hp_k / (ps['tugboat_alpha'][k] + ps['tugboat_beta'][k])
            
            for p in range(len(route) + 1):
                prev_n = route[p-1] if p > 0 else 0
                next_n = route[p] if p < len(route) else num_tasks + 1
                
                # Earliest arrival at prev_n exit
                if p == 0:
                    ready_t = 0.0
                else:
                    ready_t = sol.task_start_times[prev_n] + (ps['task_service_distance'][prev_n-1] / speed_vals[sol.task_service_speeds[prev_n]])
                
                deadline = sol.task_start_times[next_n] if next_n <= num_tasks else horizon
                dist_to = get_dist(prev_n, t_id)
                dist_from = get_dist(t_id, next_n)

                # Find most efficient speed configuration
                best_k_cfg = None
                # Iterate service speeds first (higher impact on fuel)
                for l_serv in range(3):
                    serv_time = d_serv / speed_vals[l_serv]
                    # Find slowest l_to that reaches task within TW
                    l_to_selected = -1
                    arrival_t = -1.0
                    for l_to in range(3): # 0=slow, 1=med, 2=fast
                        arr = ready_t + (dist_to / speed_vals[l_to])
                        if arr <= tw_u:
                            l_to_selected = l_to
                            arrival_t = arr
                            break # Found slowest possible to reach within window
                    
                    if l_to_selected == -1: continue
                    
                    actual_start = max(arrival_t, tw_l)
                    finish_t = actual_start + serv_time
                    
                    # Find slowest l_from that reaches next node before deadline
                    l_from_selected = -1
                    for l_from in range(3):
                        if finish_t + (dist_from / speed_vals[l_from]) <= deadline:
                            l_from_selected = l_from
                            break
                    
                    if l_from_selected == -1: continue

                    # Calculate Fuel
                    f_to = ps['tugboat_beta'][k] * hp_k * dist_to * (speed_vals[l_to_selected]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    f_from = ps['tugboat_beta'][k] * hp_k * dist_from * (speed_vals[l_from_selected]**2 / 1000.0)
                    
                    # Discount old fuel if replacing an arc
                    f_old = 0
                    if len(route) > 0 and p <= len(route):
                        old_l = sol.transit_speeds.get((k, prev_n, next_n), 1)
                        f_old = ps['tugboat_beta'][k] * hp_k * get_dist(prev_n, next_n) * (speed_vals[old_l]**2 / 1000.0)
                    
                    total_f = f_to + f_serv + f_from - f_old
                    score = total_f / hp_efficiency # Weighted by efficiency

                    if best_k_cfg is None or score < best_k_cfg['score']:
                        best_k_cfg = {
                            'score': score, 'k': k, 'p': p, 'l_to': l_to_selected, 
                            'l_serv': l_serv, 'l_from': l_from_selected, 
                            'arr_t': arrival_t, 'start_t': actual_start, 'hp': hp_k
                        }
                
                if best_k_cfg:
                    tug_candidates.append(best_k_cfg)

        # 3. Collaborative Team Building
        tug_candidates.sort(key=lambda x: x['score'])
        
        for i in range(len(tug_candidates)):
            team = [tug_candidates[i]]
            current_hp = tug_candidates[i]['hp']
            
            if current_hp >= min_hp:
                # Single tug solution
                c = team[0]
                op = InsertTaskOperator([c['k']], t_id, [c['p']], c['start_t'], c['l_serv'], [c['l_to']], [c['l_from']])
                if validate(op.run(sol)): return op, {}
                continue

            # Try to add more tugs to the team
            for j in range(i + 1, len(tug_candidates)):
                if len(team) >= max_tugs_allowed: break
                candidate = tug_candidates[j]
                if any(t['k'] == candidate['k'] for t in team): continue
                
                team.append(candidate)
                current_hp += candidate['hp']
                
                if current_hp >= min_hp:
                    # Sync start time to the latest arrival among team
                    synced_start = max(max(t['arr_t'] for t in team), tw_l)
                    if synced_start > tw_u: break 
                    
                    # Re-verify feasibility for all with synced_start
                    team_feasible = True
                    for member in team:
                        finish = synced_start + (d_serv / speed_vals[member['l_serv']])
                        next_n = sol.routes[member['k']][member['p']] if member['p'] < len(sol.routes[member['k']]) else num_tasks + 1
                        deadline = sol.task_start_times[next_n] if next_n <= num_tasks else horizon
                        if finish + (get_dist(t_id, next_n) / speed_vals[2]) > deadline:
                            team_feasible = False; break
                    
                    if team_feasible:
                        op = InsertTaskOperator(
                            tugboat_ids=[t['k'] for t in team],
                            task_id=t_id,
                            positions=[t['p'] for t in team],
                            start_time=synced_start,
                            service_speed=team[0]['l_serv'],
                            transit_speeds_to=[t['l_to'] for t in team],
                            transit_speeds_from=[t['l_from'] for t in team]
                        )
                        if validate(op.run(sol)): return op, {}
                    break # Try next base tug if this team failed

    return None, {}