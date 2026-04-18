from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def fuel_efficient_team_regret_b7a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    FuelEfficientTeamRegret Heuristic:
    1. For each unsolved task, finds the best and second-best tugboat team configurations.
    2. Calculates 'Regret' (Cost Difference) to prioritize tasks that will become much 
       more expensive (or impossible) if not scheduled immediately.
    3. Optimizes for fuel efficiency by evaluating all speed levels for the whole team.
    4. Balances spatial proximity with tugboat horsepower utilization.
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

    def get_tug_timings(tug_id: int) -> List[Tuple[float, float, int]]:
        """Returns list of (ready_time, finish_time, node_id) for each segment in route."""
        route = sol.routes[tug_id]
        timings = [(0.0, 0.0, 0)] # Start at depot
        for t in route:
            s_t = sol.task_start_times[t]
            d_s = ps['task_service_distance'][t-1]
            v_s = speed_vals[sol.task_service_speeds[t]]
            timings.append((s_t, s_t + (d_s / v_s), t))
        return timings

    task_options = []

    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_t_req = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]
        
        # Candidate tugboat-position insertions for this task
        candidate_tugs = []
        for k in range(num_tugs):
            route = sol.routes[k]
            timings = get_tug_timings(k)
            hp_k = ps['tugboat_horsepower'][k]
            
            for p in range(len(route) + 1):
                prev_node = timings[p][2]
                ready_t = timings[p][1]
                next_node = route[p] if p < len(route) else num_tasks + 1
                deadline = sol.task_start_times[next_node] if next_node <= num_tasks else ps['planning_horizon']
                
                dist_to = get_dist(prev_node, t_id)
                dist_from = get_dist(t_id, next_node)
                
                # Check feasibility and find cheapest speed config for this tug at this position
                best_k_fuel = float('inf')
                best_k_cfg = None
                
                # We prioritize lower speeds for fuel efficiency
                for l_to in range(3):
                    arr_t = ready_t + (dist_to / speed_vals[l_to])
                    if arr_t > tw_u: continue
                    
                    for l_serv in range(2): # Prefer slow/medium service speed
                        start_t = max(arr_t, tw_l)
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        
                        for l_from in range(3):
                            if end_t + (dist_from / speed_vals[l_from]) <= deadline:
                                # Fuel Calculation
                                f_to = ps['tugboat_beta'][k] * hp_k * dist_to * (speed_vals[l_to]**2 / 1000.0)
                                f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                                f_from = ps['tugboat_beta'][k] * hp_k * dist_from * (speed_vals[l_from]**2 / 1000.0)
                                total_f = f_to + f_serv + f_from
                                
                                if total_f < best_k_fuel:
                                    best_k_fuel = total_f
                                    best_k_cfg = {'fuel': total_f, 'k': k, 'p': p, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from, 'arr_t': arr_t}
                
                if best_k_cfg:
                    candidate_tugs.append(best_k_cfg)
        
        # Try to form the best and second-best teams for this task
        candidate_tugs.sort(key=lambda x: x['fuel'])
        
        teams = []
        # Simple heuristic to find two distinct team possibilities
        for offset in range(min(2, max(1, len(candidate_tugs)))):
            team_hp = 0.0
            team_configs = []
            team_max_arr = 0.0
            team_fuel = 0.0
            
            for i in range(offset, len(candidate_tugs)):
                cfg = candidate_tugs[i]
                if any(c['k'] == cfg['k'] for c in team_configs): continue
                
                team_configs.append(cfg)
                team_hp += ps['tugboat_horsepower'][cfg['k']]
                team_max_arr = max(team_max_arr, cfg['arr_t'])
                team_fuel += cfg['fuel']
                
                if team_hp >= min_hp:
                    # Found a team. Check sync feasibility
                    sync_start = max(team_max_arr, tw_l)
                    if sync_start <= tw_u:
                        teams.append({'fuel': team_fuel, 'configs': team_configs, 'start': sync_start})
                    break
                if len(team_configs) >= max_t_req:
                    break
            if len(teams) >= 2: break

        if teams:
            best_f = teams[0]['fuel']
            regret = (teams[1]['fuel'] - best_f) if len(teams) > 1 else 5000.0 # High regret if no 2nd option
            task_options.append({'task_id': t_id, 'regret': regret, 'best_team': teams[0]})

    if not task_options:
        return None, {}

    # Sort tasks by regret descending
    task_options.sort(key=lambda x: x['regret'], reverse=True)
    
    # Execute the highest regret task
    best_option = task_options[0]
    t_id = best_option['task_id']
    team = best_option['best_team']
    
    op = InsertTaskOperator(
        tugboat_ids=[c['k'] for c in team['configs']],
        task_id=t_id,
        positions=[c['p'] for c in team['configs']],
        start_time=team['start'],
        service_speed=team['configs'][0]['l_serv'],
        transit_speeds_to=[c['l_to'] for c in team['configs']],
        transit_speeds_from=[c['l_from'] for c in team['configs']]
    )
    
    try:
        if validate(op.run(sol)):
            return op, {}
    except:
        pass

    return None, {}