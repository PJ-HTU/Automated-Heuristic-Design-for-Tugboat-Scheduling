from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def bottleneck_hp_regret_a7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Bottleneck HP-Regret Heuristic:
    1. Identifies bottleneck tasks by calculating HP-demand density within time windows.
    2. For each task, finds the 'best' and 'second-best' feasible tugboat teams.
    3. Uses a regret-based selection (Best Cost - Second Best Cost) weighted by task urgency.
    4. Optimizes service speed levels to balance fuel and schedule flexibility.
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

    def get_tug_availability(k: int, pos: int) -> tuple[int, float]:
        """Returns (node_id, ready_time) for tugboat k before position pos."""
        route = sol.routes[k]
        if pos == 0:
            return 0, 0.0
        prev_task = route[pos-1]
        finish_t = sol.task_start_times[prev_task] + (ps['task_service_distance'][prev_task-1] / speed_vals[sol.task_service_speeds[prev_task]])
        return prev_task, finish_t

    def calc_fuel(k: int, dist: float, speed_idx: int, is_service: bool) -> float:
        coeff = ps['tugboat_alpha'][k] if is_service else ps['tugboat_beta'][k]
        # Fuel = coeff * HP * time * (v^3/v_mid^3) / speed -> coeff * HP * dist * (v^2/1000)
        return coeff * ps['tugboat_horsepower'][k] * dist * (speed_vals[speed_idx]**2 / 1000.0)

    task_candidates = []

    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]

        # Evaluate all possible tugboat-position assignments for this task
        possible_tugs_at_pos = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            for p in range(len(sol.routes[k]) + 1):
                from_node, ready_t = get_tug_availability(k, p)
                d_to = get_dist(from_node, t_id)
                
                # Successor info
                to_node = sol.routes[k][p] if p < len(sol.routes[k]) else num_tasks + 1
                d_from = get_dist(t_id, to_node)
                
                # Find best speed configuration for this tug at this position
                best_k_cost = float('inf')
                best_k_cfg = None
                
                for l_to in [0, 1, 2]:
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    start_t = max(arr_t, tw_l)
                    if start_t > tw_u: continue
                    
                    for l_serv in [0, 1]: # Usually slow or medium for service
                        end_t = start_t + (d_serv / speed_vals[l_serv])
                        if end_t > ps['planning_horizon']: continue
                        
                        # Check feasibility for next task in route
                        l_from = 0
                        if to_node <= num_tasks:
                            next_start = sol.task_start_times[to_node]
                            if end_t + (d_from / speed_vals[2]) > next_start: continue
                            # Find slowest feasible transit from
                            for lf in [0, 1, 2]:
                                if end_t + (d_from / speed_vals[lf]) <= next_start:
                                    l_from = lf; break
                        
                        cost = calc_fuel(k, d_to, l_to, False) + calc_fuel(k, d_serv, l_serv, True) + calc_fuel(k, d_from, l_from, False)
                        # Subtract original transit fuel if replacing an arc
                        if len(sol.routes[k]) > 0:
                            old_l = sol.transit_speeds.get((k, from_node, to_node), 1)
                            cost -= calc_fuel(k, get_dist(from_node, to_node), old_l, False)
                        
                        if cost < best_k_cost:
                            best_k_cost = cost
                            best_k_cfg = {'k': k, 'p': p, 'cost': cost, 'start_t': start_t, 'l_to': l_to, 'l_serv': l_serv, 'l_from': l_from}
                
                if best_k_cfg:
                    possible_tugs_at_pos.append(best_k_cfg)

        if not possible_tugs_at_pos:
            continue

        # Try to form the best team and second best team to calculate regret
        # Sort by efficiency (cost per HP)
        possible_tugs_at_pos.sort(key=lambda x: x['cost'] / (ps['tugboat_horsepower'][x['k']] + 0.1))
        
        def form_team(options):
            team, total_hp, team_cost, latest_start = [], 0.0, 0.0, 0.0
            used_tugs = set()
            for opt in options:
                if opt['k'] in used_tugs: continue
                team.append(opt)
                used_tugs.add(opt['k'])
                total_hp += ps['tugboat_horsepower'][opt['k']]
                team_cost += opt['cost']
                latest_start = max(latest_start, opt['start_t'])
                if total_hp >= min_hp: return team, team_cost, latest_start
                if len(team) >= max_tugs_allowed: break
            return None, float('inf'), 0.0

        best_team, best_cost, best_start = form_team(possible_tugs_at_pos)
        if not best_team: continue
        
        # Second best team (exclude the most efficient tug from the first team)
        second_best_team, second_cost, _ = form_team(possible_tugs_at_pos[1:])
        
        regret = second_cost - best_cost if second_best_team else 500.0
        # Priority: Regret + Urgency (Inverse of TW width)
        urgency = 100.0 / (tw_u - tw_l + 1.0)
        task_candidates.append({
            't_id': t_id, 
            'team': best_team, 
            'priority': regret + urgency, 
            'start_t': best_start,
            'cost': best_cost
        })

    if not task_candidates:
        return None, {}

    # Sort by priority descending
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)

    for cand in task_candidates:
        team = cand['team']
        # Use the service speed calculated for the first tug in the team
        op = InsertTaskOperator(
            tugboat_ids=[s['k'] for s in team],
            task_id=cand['t_id'],
            positions=[s['p'] for s in team],
            start_time=cand['start_t'],
            service_speed=team[0]['l_serv'],
            transit_speeds_to=[s['l_to'] for s in team],
            transit_speeds_from=[s['l_from'] for s in team]
        )
        try:
            if validate(op.run(sol)):
                return op, {}
        except:
            continue

    return None, {}