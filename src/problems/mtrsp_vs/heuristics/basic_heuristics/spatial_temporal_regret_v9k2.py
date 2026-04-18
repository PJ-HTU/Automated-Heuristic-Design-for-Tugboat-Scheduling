from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_regret_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Regret Heuristic:
    1. Evaluates tasks based on a hybrid of Spatio-Temporal proximity and HP-weighted regret.
    2. Dynamic clustering of tugboats to satisfy HP requirements.
    3. Multi-speed search with a 'slack-preservation' bias.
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

    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return 0, 0.0, ps['tugboat_fuel_capacity'][k]
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (ps['task_service_distance'][last_task-1] / speed_vals[l_s])
        # Estimation of fuel left is complex; we use a simplified check or rely on validation
        return last_task, finish_t, ps['tugboat_fuel_capacity'][k]

    task_evals = []
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]

        # Find all tugboats that could potentially reach this task
        tug_options = []
        for k in range(num_tugs):
            last_node, ready_t, fuel_cap = get_tug_info(k)
            d_to = get_dist(last_node, t_id)
            # Earliest possible arrival at max speed
            earliest_arr = ready_t + (d_to / speed_vals[2])
            if earliest_arr <= tw_u:
                # Potential cost estimate (medium speed)
                cost_est = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[1]**2 / 1000.0)
                tug_options.append({'k': k, 'arr': earliest_arr, 'ready': ready_t, 'cost': cost_est, 'node': last_node})
        
        # Sort tugs by arrival time and cost
        tug_options.sort(key=lambda x: (x['arr'], x['cost']))
        
        # Greedy Team Formation for this task
        best_team_configs = []
        # Try different starting tugs to diversify team search
        for start_idx in range(min(3, len(tug_options))):
            team = []
            team_hp = 0
            for i in range(start_idx, len(tug_options)):
                opt = tug_options[i]
                team.append(opt)
                team_hp += ps['tugboat_horsepower'][opt['k']]
                if team_hp >= min_hp:
                    break
            
            if team_hp >= min_hp and len(team) <= max_tugs:
                # Find feasible speed/time for this team
                max_ready = max(t['arr'] for t in team)
                start_t = max(max_ready, tw_l)
                
                # Simple score: Fuel + Urgency Penalty
                total_cost = sum(t['cost'] for t in team)
                urgency = 1.0 / (tw_u - start_t + 0.1)
                best_team_configs.append({'team': team, 'start_t': start_t, 'score': total_cost, 'urgency': urgency})

        if not best_team_configs:
            continue
            
        best_team_configs.sort(key=lambda x: x['score'])
        
        # Calculate Regret (difference between best and second best team config)
        regret = 0
        if len(best_team_configs) > 1:
            regret = best_team_configs[1]['score'] - best_team_configs[0]['score']
        else:
            regret = 500.0 # High priority if only one team can do it
            
        priority = regret + (best_team_configs[0]['urgency'] * 100.0)
        task_evals.append({'t_id': t_id, 'config': best_team_configs[0], 'priority': priority})

    # Sort tasks by priority (regret + urgency)
    task_evals.sort(key=lambda x: x['priority'], reverse=True)

    for eval_item in task_evals[:5]: # Check top 5 candidates
        t_id = eval_item['t_id']
        conf = eval_item['config']
        team_k = [t['k'] for t in conf['team']]
        
        # Refine speeds for the chosen team
        for l_serv in [0, 1]: # Prefer slow/medium service
            for l_to in [1, 2, 0]: # Try medium, then fast, then slow transit
                max_arr = 0
                for tk in conf['team']:
                    last_n, rdy, _ = get_tug_info(tk['k'])
                    max_arr = max(max_arr, rdy + (get_dist(last_n, t_id) / speed_vals[l_to]))
                
                start_t = max(max_arr, ps['task_time_window_lower'][t_id-1])
                if start_t > ps['task_time_window_upper'][t_id-1]:
                    continue
                
                if start_t + (ps['task_service_distance'][t_id-1] / speed_vals[l_serv]) > ps['planning_horizon']:
                    continue
                
                op = InsertTaskOperator(
                    tugboat_ids=team_k,
                    task_id=t_id,
                    positions=[len(sol.routes[k]) for k in team_k],
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(team_k),
                    transit_speeds_from=[1] * len(team_k)
                )
                
                if validate(op.run(sol)):
                    return op, {}

    return None, {}