from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def dynamic_bottleneck_slack_v3r1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Dynamic Bottleneck Slack Heuristic:
    1. Identifies tasks with the least aggregate temporal slack across the fleet.
    2. Accounts for synchronization penalties in multi-tugboat assignments.
    3. Uses a look-ahead fuel efficiency check for service speed selection.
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
        
        last_task = route[-1]
        start_t = sol.task_start_times[last_task]
        v_s = speed_vals[sol.task_service_speeds[last_task]]
        d_s = ps['task_service_distance'][last_task-1]
        finish_t = start_t + (d_s / v_s)
        
        # Estimate fuel used (simplified)
        fuel = 0.0 # Heuristic uses capacity check later
        return last_task, finish_t, fuel

    task_priorities = []
    
    for t_id in unsolved:
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        feasible_tug_options = []
        for k in range(num_tugs):
            last_node, ready_t, _ = get_tug_availability(k)
            d_to = get_dist(last_node, t_id)
            
            # Find best config for this tug to reach this task
            best_k_cost = float('inf')
            best_k_cfg = None
            
            for l_to in [0, 1, 2]:
                arr_t = ready_t + (d_to / speed_vals[l_to])
                if arr_t > tw_u: continue
                
                start_t = max(arr_t, tw_l)
                slack = tw_u - start_t
                
                # Try service speeds (prefer slow)
                for l_serv in [0, 1, 2]:
                    dur = d_serv / speed_vals[l_serv]
                    if start_t + dur > ps['planning_horizon']: continue
                    
                    # Estimate Fuel
                    hp_k = ps['tugboat_horsepower'][k]
                    f_to = ps['tugboat_beta'][k] * hp_k * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv = ps['tugboat_alpha'][k] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                    
                    # Score based on fuel and slack (negative slack is good for priority)
                    score = f_to + f_serv
                    if score < best_k_cost:
                        best_k_cost = score
                        best_k_cfg = {
                            'k': k, 'l_to': l_to, 'l_serv': l_serv, 
                            'start_t': start_t, 'slack': slack, 'cost': score
                        }
            
            if best_k_cfg:
                feasible_tug_options.append(best_k_cfg)
        
        if not feasible_tug_options:
            continue

        # Team Selection: Find cheapest team that satisfies HP
        feasible_tug_options.sort(key=lambda x: x['cost'])
        
        selected_team = []
        current_hp = 0.0
        total_team_cost = 0.0
        
        for opt in feasible_tug_options:
            selected_team.append(opt)
            current_hp += ps['tugboat_horsepower'][opt['k']]
            total_team_cost += opt['cost']
            if current_hp >= min_hp: break
            if len(selected_team) >= max_tugs_allowed: break
            
        if current_hp >= min_hp:
            # Calculate Priority: Inverse of Slack + HP Tightness
            avg_slack = sum(o['slack'] for o in selected_team) / len(selected_team)
            sync_penalty = max(o['start_t'] for o in selected_team) - min(o['start_t'] for o in selected_team)
            
            # Tasks with low slack and high sync requirements are "bottlenecks"
            priority = (100.0 / (avg_slack + 0.5)) - (sync_penalty * 2.0)
            
            task_priorities.append({
                't_id': t_id,
                'team': selected_team,
                'priority': priority,
                'cost': total_team_cost
            })

    if not task_priorities:
        return None, {}

    # Sort by priority descending
    task_priorities.sort(key=lambda x: x['priority'], reverse=True)

    for item in task_priorities:
        team = item['team']
        t_id = item['t_id']
        
        # Final synchronization of start time and service speed
        final_start_t = max(o['start_t'] for o in team)
        # Use the most fuel-efficient service speed that works for the whole team
        final_l_serv = 0
        for ls in [0, 1, 2]:
            if final_start_t + (ps['task_service_distance'][t_id-1] / speed_vals[ls]) <= ps['planning_horizon']:
                final_l_serv = ls
                break

        op = InsertTaskOperator(
            tugboat_ids=[o['k'] for o in team],
            task_id=t_id,
            positions=[len(sol.routes[o['k']]) for o in team],
            start_time=final_start_t,
            service_speed=final_l_serv,
            transit_speeds_to=[o['l_to'] for o in team],
            transit_speeds_from=[1] * len(team) # Default to medium for return/next
        )
        
        if validate(op.run(sol)):
            return op, {}

    return None, {}