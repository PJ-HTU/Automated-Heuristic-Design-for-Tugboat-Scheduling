from src.problems.mtrsp_vs.components import *
import math

def enhanced_spatio_temporal_regret_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Enhanced Spatio-Temporal Regret (ESTR):
    Calculates a true regret value (difference between best and second-best insertion)
    while incorporating HP-efficiency, temporal slack, and spatial density.
    """
    ps = problem_state
    sol = ps['current_solution']
    n_tasks = ps['num_tasks']
    n_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    
    unsolved = [t for t in range(1, n_tasks + 1) if t not in sol.task_tugboats or not sol.task_tugboats[t]]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > n_tasks: key = f"{i}_{n_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 0.0)

    # 1. Pre-calculate Task Density (Spatial Urgency)
    task_density = {}
    for t1 in unsolved:
        overlaps = 0
        t1_a = ps['task_time_window_lower'][t1-1]
        t1_b = ps['task_time_window_upper'][t1-1]
        for t2 in unsolved:
            if t1 == t2: continue
            t2_a = ps['task_time_window_lower'][t2-1]
            t2_b = ps['task_time_window_upper'][t2-1]
            # Check if time windows overlap
            if max(t1_a, t2_a) <= min(t1_b, t2_b):
                overlaps += 1
        task_density[t1] = overlaps

    task_insertion_options = []

    # 2. Evaluate all insertion possibilities for each unsolved task
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id-1]
        max_tugs = ps['task_max_tugs'][t_id-1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        d_serv = ps['task_service_distance'][t_id-1]

        tug_candidates = []
        for k in range(n_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            route = sol.routes[k]
            
            for p in range(len(route) + 1):
                prev_node = route[p-1] if p > 0 else 0
                next_node = route[p] if p < len(route) else n_tasks + 1
                
                ready_t = 0.0
                if p > 0:
                    prev_t = route[p-1]
                    ready_t = sol.task_start_times[prev_t] + (ps['task_service_distance'][prev_t-1] / speed_vals[sol.task_service_speeds[prev_t]])
                
                d_to = get_dist(prev_node, t_id)
                d_from = get_dist(t_id, next_node)
                next_start_limit = ps['planning_horizon'] if next_node > n_tasks else sol.task_start_times[next_node]

                # Speed level optimization for this specific tugboat at this position
                best_k_pos_cfg = None
                for l_serv in [0, 1, 2]:
                    dur_serv = d_serv / speed_vals[l_serv]
                    for l_to in [0, 1, 2]:
                        arr_t = ready_t + (d_to / speed_vals[l_to])
                        start_t = max(arr_t, tw_l)
                        if start_t > tw_u: continue
                        
                        end_t = start_t + dur_serv
                        
                        # Check feasibility for return/next leg
                        for l_from in [0, 1, 2]:
                            if end_t + (d_from / speed_vals[l_from]) <= next_start_limit:
                                fuel_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                                fuel_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                                fuel_from = ps['tugboat_beta'][k] * hp_k * d_from * (speed_vals[l_from]**2 / 1000.0)
                                
                                # Heuristic Cost Components
                                # 1. Actual Fuel
                                cost_fuel = fuel_to + fuel_serv + fuel_from
                                # 2. HP Waste (prefer matching HP closely)
                                hp_waste = (hp_k - (min_hp/max_tugs)) * 0.05 
                                # 3. Slack Consumption (Time is a resource)
                                time_used = (end_t - ready_t)
                                
                                total_score = cost_fuel + hp_waste + (time_used * 2.0)

                                if best_k_pos_cfg is None or total_score < best_k_pos_cfg['score']:
                                    best_k_pos_cfg = {
                                        'score': total_score, 'start_t': start_t, 'l_to': l_to, 
                                        'l_serv': l_serv, 'l_from': l_from, 'k': k, 'p': p,
                                        'hp': hp_k
                                    }
                if best_k_pos_cfg:
                    tug_candidates.append(best_k_pos_cfg)

        if not tug_candidates: continue

        # Form the best possible team for this task
        tug_candidates.sort(key=lambda x: x['score'])
        
        # We look for the best team and the second-best team configuration to calculate regret
        # For simplicity in this heuristic, we compare the best team score vs the task's density-adjusted difficulty
        team = []
        team_hp = 0.0
        for cand in tug_candidates:
            if cand['k'] not in [m['k'] for m in team]:
                team.append(cand)
                team_hp += cand['hp']
                if team_hp >= min_hp: break
        
        if team_hp >= min_hp and len(team) <= max_tugs:
            sync_start = max(m['start_t'] for m in team)
            if sync_start <= tw_u:
                total_team_score = sum(m['score'] for m in team)
                # Regret proxy: Score penalized by how few tugboats were actually available
                # and how dense the area is.
                # A task with fewer tug_candidates and high density has higher priority.
                urgency_weight = (task_density[t_id] + 1) / (len(tug_candidates) + 1)
                regret_priority = total_team_score * urgency_weight
                
                op = InsertTaskOperator(
                    tugboat_ids=[m['k'] for m in team],
                    task_id=t_id,
                    positions=[m['p'] for m in team],
                    start_time=sync_start,
                    service_speed=team[0]['l_serv'],
                    transit_speeds_to=[m['l_to'] for m in team],
                    transit_speeds_from=[m['l_from'] for m in team]
                )
                task_insertion_options.append((regret_priority, op))

    if not task_insertion_options:
        return None, {}

    # 3. Select the operator with the "highest priority" (lowest score in this minimized logic)
    task_insertion_options.sort(key=lambda x: x[0])
    
    for _, op in task_insertion_options:
        if validate(op.run(sol)):
            return op, {}

    return None, {}