from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def resource_aware_adaptive_speed_r7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Resource-Aware Adaptive Speed (RAAS) Heuristic:
    1. Focuses on balancing HP-demand with fuel-capacity preservation.
    2. Re-optimizes transit speeds for the entire local insertion window (prev -> task -> next).
    3. Uses a 'Flexibility Index' to prioritize tasks that are about to lose their feasible windows.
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
        return dist_mat.get(key, 0.0)

    def get_fuel_usage(k: int, dist: float, speed_idx: int, is_service: bool) -> float:
        coeff = ps['tugboat_alpha'][k] if is_service else ps['tugboat_beta'][k]
        # Formula: coeff * HP * dist * (v^2 / 1000)
        return coeff * ps['tugboat_horsepower'][k] * dist * (speed_vals[speed_idx]**2 / 1000.0)

    # Pre-calculate current fuel usage for each tug
    tug_fuel_used = [0.0] * num_tugs
    for k in range(num_tugs):
        curr_node = 0
        for task in sol.routes[k]:
            d_to = get_dist(curr_node, task)
            l_to = sol.transit_speeds.get((k, curr_node, task), 1)
            tug_fuel_used[k] += get_fuel_usage(k, d_to, l_to, False)
            
            d_serv = ps['task_service_distance'][task-1]
            l_serv = sol.task_service_speeds[task]
            tug_fuel_used[k] += get_fuel_usage(k, d_serv, l_serv, True)
            curr_node = task
        # Final leg to depot
        d_end = get_dist(curr_node, num_tasks + 1)
        l_end = sol.transit_speeds.get((k, curr_node, num_tasks + 1), 1)
        tug_fuel_used[k] += get_fuel_usage(k, d_end, l_end, False)

    task_rankings = []
    
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        tugboat_candidates = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            fuel_cap = ps['tugboat_fuel_capacity'][k]
            
            for p in range(len(sol.routes[k]) + 1):
                # Identify surrounding nodes
                if p == 0:
                    prev_node, ready_t = 0, 0.0
                else:
                    prev_task = sol.routes[k][p-1]
                    prev_node = prev_task
                    ready_t = sol.task_start_times[prev_task] + (ps['task_service_distance'][prev_task-1] / speed_vals[sol.task_service_speeds[prev_task]])
                
                next_node = sol.routes[k][p] if p < len(sol.routes[k]) else num_tasks + 1
                next_start = sol.task_start_times[next_node] if next_node <= num_tasks else ps['planning_horizon']
                
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                d_orig = get_dist(prev_node, next_node)
                
                # Evaluation of speed levels for this specific (tug, position)
                best_k_cost = float('inf')
                best_k_cfg = None
                
                # Check all speed combinations
                for l_to in [0, 1, 2]:
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    start_t = max(arr_t, tw_l)
                    
                    for l_serv in [0, 1]: # Service speed (0=slow, 1=med)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t > ps['planning_horizon']: continue
                        
                        for l_from in [0, 1, 2]:
                            if end_t + (d_from / speed_vals[l_from]) > next_start: continue
                            
                            f_to = get_fuel_usage(k, d_to, l_to, False)
                            f_serv = get_fuel_usage(k, d_serv, l_serv, True)
                            f_from = get_fuel_usage(k, d_from, l_from, False)
                            
                            # Calculate marginal increase
                            l_orig = sol.transit_speeds.get((k, prev_node, next_node), 1)
                            f_orig = get_fuel_usage(k, d_orig, l_orig, False)
                            marginal_fuel = f_to + f_serv + f_from - f_orig
                            
                            if tug_fuel_used[k] + marginal_fuel <= fuel_cap:
                                if marginal_fuel < best_k_cost:
                                    best_k_cost = marginal_fuel
                                    best_k_cfg = {
                                        'k': k, 'p': p, 'cost': marginal_fuel, 
                                        'start_t': start_t, 'l_to': l_to, 
                                        'l_serv': l_serv, 'l_from': l_from,
                                        'slack_impact': (next_start - (end_t + d_from/speed_vals[l_from]))
                                    }
                
                if best_k_cfg:
                    tugboat_candidates.append(best_k_cfg)
        
        if not tugboat_candidates:
            continue

        # Team formation: prioritize cost/HP but weight by fuel availability
        tugboat_candidates.sort(key=lambda x: x['cost'] / (ps['tugboat_horsepower'][x['k']] * (1.1 - tug_fuel_used[x['k']]/ps['tugboat_fuel_capacity'][x['k']])))
        
        team, current_hp, total_cost, latest_start = [], 0.0, 0.0, 0.0
        used_tugs = set()
        for cand in tugboat_candidates:
            if cand['k'] in used_tugs: continue
            team.append(cand)
            used_tugs.add(cand['k'])
            current_hp += ps['tugboat_horsepower'][cand['k']]
            total_cost += cand['cost']
            latest_start = max(latest_start, cand['start_t'])
            if current_hp >= min_hp: break
            if len(team) >= max_tugs: break
            
        if current_hp >= min_hp:
            # Priority: High regret-like urgency combined with cost efficiency
            # We use a 'Flexibility Index': how tight is the time window relative to requirements
            flex_index = (tw_u - latest_start) / ( (d_serv/speed_vals[1]) + 0.1 )
            priority = (1000.0 / (flex_index + 0.5)) - (total_cost / 50.0)
            task_rankings.append({'t_id': t_id, 'team': team, 'priority': priority, 'start_t': latest_start})

    if not task_rankings:
        return None, {}

    # Sort and execute the best candidate
    task_rankings.sort(key=lambda x: x['priority'], reverse=True)
    
    for best_cand in task_rankings:
        team = best_cand['team']
        # Choosing the most conservative service speed among the team to ensure synchronization
        sync_service_speed = max(m['l_serv'] for m in team)
        
        op = InsertTaskOperator(
            tugboat_ids=[m['k'] for m in team],
            task_id=best_cand['t_id'],
            positions=[m['p'] for m in team],
            start_time=best_cand['start_t'],
            service_speed=sync_service_speed,
            transit_speeds_to=[m['l_to'] for m in team],
            transit_speeds_from=[m['l_from'] for m in team]
        )
        
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}