from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def dynamic_slack_priority_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Dynamic Slack-Priority Heuristic:
    1. Evaluates tasks based on 'Slack Time' - the buffer between earliest arrival and window close.
    2. Uses HP-Density (HP/Fuel) to select the most efficient tugboat teams.
    3. Synchronizes arrival times for multi-tugboat assignments to minimize idle time.
    4. Balances fuel consumption and temporal urgency using a weighted priority score.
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

    def get_tug_availability(k: int) -> Tuple[int, float, float]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0, 0.0
        
        curr_fuel = 0.0
        curr_time = 0.0
        prev_node = 0
        for t_idx in route:
            d_to = get_dist(prev_node, t_idx)
            l_to = sol.transit_speeds.get((k, prev_node, t_idx), 1)
            f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
            
            start_t = sol.task_start_times[t_idx]
            l_serv = sol.task_service_speeds[t_idx]
            d_serv = ps['task_service_distance'][t_idx-1]
            f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv * (speed_vals[l_serv]**2 / 1000.0)
            
            curr_fuel += (f_to + f_serv)
            curr_time = start_t + (d_serv / speed_vals[l_serv])
            prev_node = t_idx
        return prev_node, curr_time, curr_fuel

    # Pre-calculate tugboat states
    tug_states = [get_tug_availability(k) for k in range(num_tugs)]
    
    task_candidates = []
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_used = tug_states[k]
            d_to = get_dist(last_node, t_id)
            hp_k = ps['tugboat_horsepower'][k]
            
            # Find best speed level for this specific tug
            best_k_fuel = float('inf')
            best_k_cfg = None
            
            for l_to in range(3):
                arr_t = ready_t + (d_to / speed_vals[l_to])
                if arr_t > tw_u: continue
                
                start_t = max(arr_t, tw_l)
                for l_serv in range(3):
                    t_serv = d_serv / speed_vals[l_serv]
                    if start_t + t_serv > ps['planning_horizon']: continue
                    
                    f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    
                    if fuel_used + f_to + f_serv > ps['tugboat_fuel_capacity'][k]: continue
                    
                    if f_to + f_serv < best_k_fuel:
                        best_k_fuel = f_to + f_serv
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'fuel': f_to + f_serv,
                            'hp_density': hp_k / (f_to + f_serv + 0.1)
                        }
            
            if best_k_cfg:
                tug_options.append(best_k_cfg)
        
        if not tug_options: continue

        # Team Selection: Prioritize HP Density (Efficiency)
        tug_options.sort(key=lambda x: x['hp_density'], reverse=True)
        
        selected_team = []
        current_hp = 0.0
        for opt in tug_options:
            selected_team.append(opt)
            current_hp += ps['tugboat_horsepower'][opt['k']]
            if current_hp >= min_hp: break
            if len(selected_team) >= max_tugs_allowed: break
            
        if current_hp >= min_hp:
            # Sync start time and service speed
            final_start_t = max(o['start_t'] for o in selected_team)
            if final_start_t <= tw_u:
                # Calculate Slack: How much later could we have started?
                # Using max speed arrival as the baseline for 'earliest possible'
                earliest_possible_arrivals = []
                for o in selected_team:
                    last_node, ready_t, _ = tug_states[o['k']]
                    earliest_possible_arrivals.append(ready_t + (get_dist(last_node, t_id) / speed_vals[2]))
                
                slack = tw_u - max(max(earliest_possible_arrivals), tw_l)
                total_team_fuel = sum(o['fuel'] for o in selected_team)
                
                # Priority: Low slack (high urgency) and low fuel
                priority = (1.0 / (slack + 0.5)) * 1000.0 - (total_team_fuel / 100.0)
                
                task_candidates.append({
                    't_id': t_id,
                    'team': selected_team,
                    'start_t': final_start_t,
                    'priority': priority
                })

    if not task_candidates:
        return None, {}

    # Sort tasks by priority descending
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)

    for cand in task_candidates:
        team = cand['team']
        # Use the most common or slowest service speed among team for safety
        sync_l_serv = max(o['l_serv'] for o in team)
        
        op = InsertTaskOperator(
            tugboat_ids=[o['k'] for o in team],
            task_id=cand['t_id'],
            positions=[len(sol.routes[o['k']]) for o in team],
            start_time=cand['start_t'],
            service_speed=sync_l_serv,
            transit_speeds_to=[o['l_to'] for o in team],
            transit_speeds_from=[0] * len(team) # Default to slow return to save fuel
        )
        
        try:
            new_sol = op.run(sol)
            if validate(new_sol):
                return op, {}
        except:
            continue

    return None, {}