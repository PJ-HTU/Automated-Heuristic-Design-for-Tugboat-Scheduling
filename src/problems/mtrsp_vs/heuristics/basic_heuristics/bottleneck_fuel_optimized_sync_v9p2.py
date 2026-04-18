from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def bottleneck_fuel_optimized_sync_v9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Bottleneck-First synchronized insertion with fuel-efficient speed selection.
    Focuses on tasks with high HP demand relative to local tugboat supply.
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

    # 1. Identify Bottleneck Tasks
    # A task is a bottleneck if (HP_req / Total_HP_Available_in_Window) is high.
    task_scarcity = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        min_hp = ps['task_min_horsepower'][t_id-1]
        
        available_hp_in_window = 0.0
        potential_tugs = 0
        for k in range(num_tugs):
            # Check if tug k can reach task t_id from depot within TW at max speed
            if (get_dist(0, t_id) / speed_vals[2]) <= tw_u:
                available_hp_in_window += ps['tugboat_horsepower'][k]
                potential_tugs += 1
        
        # Scarcity Index: Higher means harder to satisfy
        scarcity = min_hp / (available_hp_in_window + 1.0)
        # Add a temporal urgency component
        urgency = 1.0 / (tw_u - tw_l + 1.0)
        task_scarcity.append((scarcity + urgency, t_id))
    
    task_scarcity.sort(key=lambda x: x[0], reverse=True)

    # 2. Process tasks by scarcity
    for _, t_id in task_scarcity[:12]:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs_allowed = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        # Collect all valid insertion points for all tugboats
        candidate_insertions = []
        for k in range(num_tugs):
            route = sol.routes[k]
            hp_k = ps['tugboat_horsepower'][k]
            
            for p in range(len(route) + 1):
                prev_node = route[p-1] if p > 0 else 0
                next_node = route[p] if p < len(route) else num_tasks + 1
                
                # Ready time of tug at prev_node
                if p == 0:
                    ready_t = 0.0
                else:
                    prev_task = route[p-1]
                    ready_t = sol.task_start_times[prev_task] + (ps['task_service_distance'][prev_task-1] / speed_vals[sol.task_service_speeds[prev_task]])
                
                # Deadline to reach next_node
                deadline = sol.task_start_times[next_node] if next_node <= num_tasks else ps['planning_horizon']
                
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                
                # Evaluate transition at different speeds
                for l_to in [1, 0, 2]: # Try medium, then slow, then fast
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    # Heuristic fuel cost (simplified)
                    f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                    
                    candidate_insertions.append({
                        'k': k, 'p': p, 'arr_t': arr_t, 'hp': hp_k, 
                        'f_to': f_to, 'd_from': d_from, 'deadline': deadline,
                        'l_to': l_to
                    })

        # 3. Greedy Team Formation for the specific task
        # Sort candidates by arrival time and fuel efficiency
        candidate_insertions.sort(key=lambda x: (x['arr_t'], x['f_to']))
        
        selected_team = []
        current_hp = 0.0
        
        for cand in candidate_insertions:
            if any(c['k'] == cand['k'] for c in selected_team):
                continue
            
            selected_team.append(cand)
            current_hp += cand['hp']
            
            if current_hp >= min_hp or len(selected_team) >= max_tugs_allowed:
                if current_hp < min_hp: continue
                
                # Determine synchronized start time
                sync_start = max(tw_l, max(c['arr_t'] for c in selected_team))
                if sync_start > tw_u:
                    # Try removing the latest arriving tug and continue
                    latest_tug = max(selected_team, key=lambda x: x['arr_t'])
                    selected_team.remove(latest_tug)
                    current_hp -= latest_tug['hp']
                    continue
                
                # Evaluate Service Speed (prioritize slow for fuel)
                for l_serv in [0, 1, 2]:
                    dur_serv = d_serv / speed_vals[l_serv]
                    end_t = sync_start + dur_serv
                    
                    # Verify feasibility for all tugs to reach their next nodes
                    team_valid = True
                    transit_speeds_from = []
                    for c in selected_team:
                        reachable = False
                        for l_from in [0, 1, 2]:
                            if end_t + (c['d_from'] / speed_vals[l_from]) <= c['deadline']:
                                transit_speeds_from.append(l_from)
                                reachable = True
                                break
                        if not reachable:
                            team_valid = False
                            break
                    
                    if team_valid:
                        op = InsertTaskOperator(
                            tugboat_ids=[c['k'] for c in selected_team],
                            task_id=t_id,
                            positions=[c['p'] for c in selected_team],
                            start_time=sync_start,
                            service_speed=l_serv,
                            transit_speeds_to=[c['l_to'] for c in selected_team],
                            transit_speeds_from=transit_speeds_from
                        )
                        try:
                            if validate(op.run(sol)):
                                return op, {}
                        except:
                            continue
                
                # If team failed at all service speeds, backtrack slightly
                if len(selected_team) >= max_tugs_allowed:
                    break

    return None, {}