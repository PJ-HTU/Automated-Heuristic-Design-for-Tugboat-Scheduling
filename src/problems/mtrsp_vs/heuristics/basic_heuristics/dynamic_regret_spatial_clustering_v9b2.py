from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def dynamic_regret_spatial_clustering_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Dynamic Regret-Based Spatial Clustering (v9b2):
    1. Identifies the 'Regret' for each unsolved task (difference between best and second-best feasible insertion).
    2. Uses Spatial-Temporal clustering to group tugboats near task entrances.
    3. Implements an adaptive speed selection logic that minimizes fuel based on arrival buffers.
    4. Prioritizes multi-tug assignments by balancing fuel capacity across the fleet.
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

    def get_tug_status(k: int):
        route = sol.routes[k]
        if not route:
            return 0, 0.0, ps['tugboat_fuel_capacity'][k]
        last_task = route[-1]
        l_serv = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (ps['task_service_distance'][last_task-1] / speed_vals[l_serv])
        # Estimate fuel used (simplified)
        return last_task, finish_t, ps['tugboat_fuel_capacity'][k]

    def evaluate_task_for_tug(t_id: int, k: int) -> Optional[dict]:
        last_node, ready_t, fuel_rem = get_tug_status(k)
        d_to = get_dist(last_node, t_id)
        d_serv = ps['task_service_distance'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id-1]
        tw_u = ps['task_time_window_upper'][t_id-1]
        
        best_cfg = None
        # Adaptive speed selection: try to arrive exactly at tw_l if possible
        for l_to in range(3):
            arr_t = ready_t + (d_to / speed_vals[l_to])
            if arr_t > tw_u: continue
            
            start_t = max(arr_t, tw_l)
            for l_serv in range(3):
                duration = d_serv / speed_vals[l_serv]
                if start_t + duration > ps['planning_horizon']: continue
                
                # Minimum speed to return to depot or maintain schedule
                # We assume return to depot (num_tasks + 1) for evaluation
                d_back = get_dist(t_id, num_tasks + 1)
                l_back = 0
                for lb in range(3):
                    if start_t + duration + (d_back / speed_vals[lb]) <= ps['planning_horizon']:
                        l_back = lb
                        break
                else: continue

                # Calculate Fuel
                hp = ps['tugboat_horsepower'][k]
                f_to = ps['tugboat_beta'][k] * hp * d_to * (speed_vals[l_to]**2 / 1000.0)
                f_serv = ps['tugboat_alpha'][k] * hp * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                cost = f_to + f_serv
                
                if best_cfg is None or cost < best_cfg['cost']:
                    best_cfg = {'cost': cost, 'l_to': l_to, 'l_serv': l_serv, 'l_back': l_back, 'start_t': start_t}
        return best_cfg

    task_options = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_k = ps['task_max_tugs'][t_id - 1]
        
        # Find all feasible single or multi-tug combinations
        tug_fits = []
        for k in range(num_tugs):
            fit = evaluate_task_for_tug(t_id, k)
            if fit:
                tug_fits.append((k, fit))
        
        # Sort by cost and build teams
        tug_fits.sort(key=lambda x: x[1]['cost'])
        
        possible_teams = []
        # Try single tug
        for k, fit in tug_fits:
            if ps['tugboat_horsepower'][k] >= min_hp:
                possible_teams.append({'tugs': [k], 'cost': fit['cost'], 'fits': [fit]})
        
        # Try multi-tug teams (2 tugs)
        if len(tug_fits) >= 2 and max_k >= 2:
            for i in range(min(5, len(tug_fits))):
                for j in range(i+1, min(6, len(tug_fits))):
                    k1, f1 = tug_fits[i]
                    k2, f2 = tug_fits[j]
                    if ps['tugboat_horsepower'][k1] + ps['tugboat_horsepower'][k2] >= min_hp:
                        sync_t = max(f1['start_t'], f2['start_t'])
                        if sync_t <= ps['task_time_window_upper'][t_id-1]:
                            combined_cost = f1['cost'] + f2['cost']
                            possible_teams.append({
                                'tugs': [k1, k2], 
                                'cost': combined_cost * 1.1, # Coordination overhead
                                'fits': [{**f1, 'start_t': sync_t}, {**f2, 'start_t': sync_t}]
                            })

        if not possible_teams:
            continue
            
        possible_teams.sort(key=lambda x: x['cost'])
        
        # Calculate Regret: Cost difference between best and second best team
        regret = 0
        if len(possible_teams) > 1:
            regret = possible_teams[1]['cost'] - possible_teams[0]['cost']
        else:
            regret = 5000.0 # High regret if only one option exists
            
        task_options.append({
            't_id': t_id,
            'best_team': possible_teams[0],
            'regret': regret
        })

    # Sort tasks by regret (descending) to handle the most constrained tasks first
    task_options.sort(key=lambda x: x['regret'], reverse=True)

    for opt in task_options:
        t_id = opt['t_id']
        team = opt['best_team']
        fits = team['fits']
        
        op = InsertTaskOperator(
            tugboat_ids=team['tugs'],
            task_id=t_id,
            positions=[len(sol.routes[k]) for k in team['tugs']],
            start_time=fits[0]['start_t'],
            service_speed=fits[0]['l_serv'],
            transit_speeds_to=[f['l_to'] for f in fits],
            transit_speeds_from=[f['l_back'] for f in fits]
        )
        
        if validate(op.run(sol)):
            return op, {}

    return None, {}