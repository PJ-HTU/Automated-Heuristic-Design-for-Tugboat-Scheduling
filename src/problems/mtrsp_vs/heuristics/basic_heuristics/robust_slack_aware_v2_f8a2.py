from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_slack_aware_v2_f8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Slack-Aware heuristic: 
    1. Uses a more robust urgency metric (Dynamic Slack).
    2. Explores a wider range of tugboat combinations and speed levels.
    3. Evaluates insertions based on marginal fuel cost to ensure stability across instances.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    validate = ps['validation_solution']
    get_ps = ps['get_problem_state']
    
    speed_vals = ps['speed_values']
    tw_lower = ps['task_time_window_lower']
    tw_upper = ps['task_time_window_upper']
    task_d_serv = ps['task_service_distance']
    tug_hp = ps['tugboat_horsepower']
    tug_cap = ps['tugboat_fuel_capacity']
    
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved_tasks:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return ps['distance_matrix'].get(key, float('inf'))

    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Enhanced Task Prioritization
    # Combined metric: Tightness of TW + Proximity to current time
    task_priorities = []
    for t_id in unsolved_tasks:
        tw_width = tw_upper[t_id-1] - tw_lower[t_id-1]
        # Urgency is a factor of how soon it starts and how narrow the window is
        urgency = tw_lower[t_id-1] + tw_width * 0.8
        task_priorities.append((urgency, t_id))
    task_priorities.sort()

    best_op = None
    best_marginal_cost = float('inf')
    
    # Increase search breadth for stability
    top_n_tasks = kwargs.get('top_n_tasks', 12)
    
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # 2. Evaluate Candidate Tugboats
        candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_info(k)
            dist_to = get_dist(last_node, task_id)
            # Earliest possible arrival at medium speed
            est_arrival = ready_t + (dist_to / speed_vals[1])
            if est_arrival <= tw_upper[task_id-1]:
                candidates.append({
                    'id': k,
                    'last_node': last_node,
                    'ready_t': ready_t,
                    'dist_to': dist_to,
                    'est_arrival': est_arrival
                })
        
        # Sort candidates by arrival time and fuel efficiency (hp-weighted)
        candidates.sort(key=lambda x: x['est_arrival'])

        # 3. Explore potential team sizes
        for team_size in range(1, max_t_req + 1):
            if team_size > len(candidates): break
            
            selected_tugs = candidates[:team_size]
            total_hp = sum(tug_hp[c['id']] for c in selected_tugs)
            
            if total_hp < min_hp_req:
                continue
            
            # 4. Speed Optimization for this team
            tug_ids = [c['id'] for c in selected_tugs]
            positions = [len(sol.routes[c['id']]) for c in selected_tugs]
            
            for l_serv in [0, 1, 2]: # Try all service speeds
                service_time = task_d_serv[task_id-1] / speed_vals[l_serv]
                
                for l_to in [1, 0, 2]: # Prioritize medium, then slow, then fast
                    # Latest arrival among all team members
                    max_arr = 0.0
                    for c in selected_tugs:
                        arr = c['ready_t'] + (c['dist_to'] / speed_vals[l_to])
                        max_arr = max(max_arr, arr)
                    
                    start_t = max(max_arr, tw_lower[task_id-1])
                    
                    if start_t > tw_upper[task_id-1]: continue
                    if start_t + service_time > ps['planning_horizon']: continue
                    
                    # Heuristic fuel check: don't run full validation if obviously too much
                    # (Standardizing on transit speed 1 for the return to depot)
                    op = InsertTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=task_id,
                        positions=positions,
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * team_size,
                        transit_speeds_from=[1] * team_size
                    )
                    
                    try:
                        new_sol = op.run(sol)
                        if validate(new_sol):
                            new_ps = get_ps(new_sol)
                            # Marginal cost: actual cost increase
                            marginal = new_ps['total_cost'] - ps['total_cost']
                            
                            if marginal < best_marginal_cost:
                                best_marginal_cost = marginal
                                best_op = op
                                
                            # If we found a very efficient solution for this task, 
                            # we can stop searching speeds for this specific team
                            if marginal < 500: break 
                    except:
                        continue
                if best_op and best_marginal_cost < 1000: break
            if best_op: break # Found a feasible team for this task

        # If we have a reasonably good operator for a high priority task, return it
        if best_op and best_marginal_cost < ps['penalty_weight']:
            return best_op, {}

    return best_op, {}