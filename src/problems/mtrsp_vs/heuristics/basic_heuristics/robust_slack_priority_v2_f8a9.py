from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_slack_priority_v2_f8a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved TimeWindowSlackPriority:
    1. Uses a more robust priority metric combining urgency and flexibility.
    2. Evaluates multiple tugboat selection strategies (proximity vs resource-efficiency).
    3. Expands the speed search space to ensure feasibility in tight windows.
    4. Calculates marginal fuel costs to choose the most efficient feasible insertion.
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
    tug_alpha = ps['tugboat_alpha']
    tug_beta = ps['tugboat_beta']
    planning_h = ps['planning_horizon']

    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved_tasks:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return ps['distance_matrix'].get(key, float('inf'))

    def get_tug_end_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route: return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Robust Priority: Urgency (Lower Bound) + Slack (Window Width)
    task_priorities = []
    for t_id in unsolved_tasks:
        # Priority = Earliest Start + 0.5 * Window Width
        # Tasks that must start early or have very tight windows come first
        urgency = tw_lower[t_id-1]
        slack = tw_upper[t_id-1] - tw_lower[t_id-1]
        priority_score = urgency + 0.5 * slack
        task_priorities.append((priority_score, t_id))
    task_priorities.sort()

    top_n_tasks = kwargs.get('top_n_tasks', 5)
    best_op = None
    best_cost_gain = float('inf')

    # 2. Evaluate top tasks
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Tugboat Analysis
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_end_info(k)
            dist_to = get_dist(last_node, task_id)
            # Travel time at medium speed
            est_arrival = ready_t + (dist_to / speed_vals[1])
            if est_arrival <= tw_upper[task_id-1]:
                tug_candidates.append({
                    'id': k,
                    'dist': dist_to,
                    'ready_t': ready_t,
                    'hp': tug_hp[k],
                    'last_node': last_node
                })
        
        if not tug_candidates: continue

        # Strategy A: Closest Tugboats; Strategy B: Smallest Capable (Resource preservation)
        strategies = [
            sorted(tug_candidates, key=lambda x: x['dist']),
            sorted(tug_candidates, key=lambda x: x['hp'])
        ]

        for tug_list in strategies:
            selected_tugs = []
            current_hp = 0.0
            for tug_info in tug_list:
                selected_tugs.append(tug_info)
                current_hp += tug_info['hp']
                if current_hp >= min_hp_req: break
                if len(selected_tugs) >= max_t_req: break
            
            if current_hp < min_hp_req: continue
            
            t_ids = [t['id'] for t in selected_tugs]
            
            # 3. Speed Optimization (Full Search for Robustness)
            for l_to in [1, 0, 2]: # Try medium, then slow, then fast
                for l_serv in [1, 0, 2]:
                    # Calculate arrival
                    max_arrival = 0.0
                    for t_info in selected_tugs:
                        arr = t_info['ready_t'] + (t_info['dist'] / speed_vals[l_to])
                        max_arrival = max(max_arrival, arr)
                    
                    start_t = max(max_arrival, tw_lower[task_id-1])
                    if start_t > tw_upper[task_id-1]: continue
                    
                    finish_t = start_t + (task_d_serv[task_id-1] / speed_vals[l_serv])
                    if finish_t > planning_h: continue
                    
                    # Heuristic Marginal Cost (Fuel Estimate)
                    # ψ = α * HP * d * (v^2/1000), φ = β * HP * d * (v^2/1000)
                    total_fuel = 0.0
                    for t_info in selected_tugs:
                        k = t_info['id']
                        # Transit to
                        total_fuel += tug_beta[k] * tug_hp[k] * t_info['dist'] * (speed_vals[l_to]**2 / 1000.0)
                        # Service
                        total_fuel += tug_alpha[k] * tug_hp[k] * task_d_serv[task_id-1] * (speed_vals[l_serv]**2 / 1000.0)

                    if total_fuel < best_cost_gain:
                        op = InsertTaskOperator(
                            tugboat_ids=t_ids,
                            task_id=task_id,
                            positions=[len(sol.routes[k]) for k in t_ids],
                            start_time=start_t,
                            service_speed=l_serv,
                            transit_speeds_to=[l_to] * len(t_ids),
                            transit_speeds_from=[1] * len(t_ids) # Default to medium for return
                        )
                        try:
                            if validate(op.run(sol)):
                                best_cost_gain = total_fuel
                                best_op = op
                        except:
                            continue
        
        # If we found a valid operator for this task, return to keep it greedy but stable
        if best_op:
            return best_op, {}

    return None, {}