from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def bottleneck_resource_aware_team_f2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    BottleneckResourceAwareTeam Heuristic:
    1. Identifies 'bottleneck' tasks based on HP demand and TW tightness.
    2. Scores tugboats by a combination of HP-utility and temporal availability.
    3. Builds teams by optimizing the 'Straggler' arrival time.
    4. Selects speeds to balance immediate feasibility with future route flexibility.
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

    # 1. Identify Task Urgency and Bottleneck Level
    task_bottleneck_scores = []
    for t_id in unsolved:
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        hp_req = ps['task_min_horsepower'][t_id-1]
        # Urgency: High HP demand + Narrow TW
        urgency = (hp_req / 1000.0) / (max(0.1, tw_width))
        task_bottleneck_scores.append((urgency, t_id))
    
    # Sort by urgency descending
    task_bottleneck_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 2. Evaluate top candidates
    for _, t_id in task_bottleneck_scores[:10]:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]

        candidate_insertions = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            route = sol.routes[k]
            
            # Identify current route timings
            timings = [(0.0, 0.0, 0)] # (ready_to_start_transit, finish_node_time, node_id)
            for r_task in route:
                s_t = sol.task_start_times[r_task]
                v_s = speed_vals[sol.task_service_speeds[r_task]]
                f_t = s_t + (ps['task_service_distance'][r_task-1] / v_s)
                timings.append((s_t, f_t, r_task))
            
            for p in range(len(route) + 1):
                prev_node = timings[p][2]
                ready_t = timings[p][1]
                next_node = route[p] if p < len(route) else num_tasks + 1
                deadline = sol.task_start_times[next_node] if next_node <= num_tasks else ps['planning_horizon']
                
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                
                # Evaluate best speed for this specific tug's contribution
                for l_to in [1, 2, 0]: # Try medium, then fast, then slow
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    # Estimate earliest possible finish to check feasibility with next node
                    # Use medium service speed (1) as baseline for feasibility
                    for l_serv in [1, 0]:
                        start_t_est = max(arr_t, tw_l)
                        end_t_est = start_t_est + (d_serv / speed_vals[l_serv])
                        
                        # Can we make it to the next task in the route?
                        # Use fast transit (2) to check absolute feasibility
                        if end_t_est + (d_from / speed_vals[2]) <= deadline:
                            # Efficiency Score: Fuel cost per HP contributed
                            f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                            f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[1]**2 / 1000.0)
                            candidate_insertions.append({
                                'k': k, 'p': p, 'arr_t': arr_t, 'hp': hp_k, 
                                'fuel_est': f_to + f_serv, 'l_to': l_to, 'l_serv': l_serv
                            })
                            break # Found a feasible speed config for this k,p

        # 3. Build Team from candidates
        # Sort by arrival time primarily to find teams that can actually meet at the task
        candidate_insertions.sort(key=lambda x: x['arr_t'])
        
        # Sliding window / Greedy selection to find a team
        for i in range(len(candidate_insertions)):
            team = []
            current_hp = 0.0
            for j in range(i, len(candidate_insertions)):
                c = candidate_insertions[j]
                if any(tc['k'] == c['k'] for tc in team): continue
                team.append(c)
                current_hp += c['hp']
                
                if current_hp >= min_hp and len(team) <= max_tugs:
                    # Valid team found
                    max_arr = max(tc['arr_t'] for tc in team)
                    start_time = max(max_arr, tw_l)
                    
                    # Final check on transit_from for all team members
                    team_final_configs = []
                    feasible_team = True
                    for tc in team:
                        k_idx = tc['k']
                        p_idx = tc['p']
                        route_k = sol.routes[k_idx]
                        next_node = route_k[p_idx] if p_idx < len(route_k) else num_tasks + 1
                        deadline = sol.task_start_times[next_node] if next_node <= num_tasks else ps['planning_horizon']
                        
                        dist_f = get_dist(t_id, next_node)
                        end_t = start_time + (d_serv / speed_vals[tc['l_serv']])
                        
                        # Choose best l_from
                        best_l_from = -1
                        for lf in [0, 1, 2]:
                            if end_t + (dist_f / speed_vals[lf]) <= deadline:
                                best_l_from = lf
                                break
                        
                        if best_l_from == -1:
                            feasible_team = False
                            break
                        tc['l_from'] = best_l_from
                        team_final_configs.append(tc)
                    
                    if feasible_team:
                        op = InsertTaskOperator(
                            tugboat_ids=[tc['k'] for tc in team_final_configs],
                            task_id=t_id,
                            positions=[tc['p'] for tc in team_final_configs],
                            start_time=start_time,
                            service_speed=team_final_configs[0]['l_serv'],
                            transit_speeds_to=[tc['l_to'] for tc in team_final_configs],
                            transit_speeds_from=[tc['l_from'] for tc in team_final_configs]
                        )
                        try:
                            if validate(op.run(sol)):
                                return op, {}
                        except:
                            continue
                if len(team) >= max_tugs:
                    break

    return None, {}