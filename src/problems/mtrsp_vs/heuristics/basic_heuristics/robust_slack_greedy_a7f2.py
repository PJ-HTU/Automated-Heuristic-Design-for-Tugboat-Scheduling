from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_greedy_a7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Robust Slack-based Greedy heuristic.
    Calculates dynamic slack based on current tugboat positions and evaluates 
    multiple team configurations and speed levels to minimize fuel impact.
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
    planning_h = ps['planning_horizon']

    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved_tasks:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return ps['distance_matrix'].get(key, 1e6)

    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_t = route[-1]
        finish_t = sol.task_start_times[last_t] + (task_d_serv[last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        return last_t, finish_t

    # Pre-calculate tugboat statuses
    tug_status = [get_tug_info(k) for k in range(num_tugs)]

    # 1. Calculate Dynamic Slack and Urgency
    # Priority = (Latest Start - Earliest Reachable Start)
    task_candidates = []
    for t_id in unsolved_tasks:
        # Estimate earliest reachability across all tugs
        earliest_reach = []
        for k in range(num_tugs):
            lnode, rdy = tug_status[k]
            # Assume medium speed (index 1) for estimation
            travel_t = get_dist(lnode, t_id) / speed_vals[1]
            earliest_reach.append(rdy + travel_t)
        
        # Take the average of the N best tugs (based on task_max_tugs)
        earliest_reach.sort()
        n_needed = ps['task_max_tugs'][t_id-1]
        avg_earliest = sum(earliest_reach[:n_needed]) / n_needed
        
        dynamic_slack = tw_upper[t_id-1] - max(tw_lower[t_id-1], avg_earliest)
        # Filter out tasks that are likely impossible
        if dynamic_slack < -1.0: continue 
        
        # Tie-breaker: earlier time window lower bound
        task_candidates.append((dynamic_slack, tw_lower[t_id-1], t_id))

    task_candidates.sort() # Smallest slack first

    best_op = None
    best_marginal_cost = float('inf')
    
    # 2. Evaluate top N candidates more thoroughly
    top_n = kwargs.get('top_n', 5)
    for _, _, task_id in task_candidates[:top_n]:
        min_hp = ps['task_min_horsepower'][task_id-1]
        max_tugs_allowed = ps['task_max_tugs'][task_id-1]
        
        # Rank tugs for this specific task based on arrival time and fuel efficiency
        tug_scores = []
        for k in range(num_tugs):
            lnode, rdy = tug_status[k]
            dist = get_dist(lnode, task_id)
            # arrival time at medium speed
            arrival = rdy + (dist / speed_vals[1])
            # fuel efficiency proxy: HP * distance
            fuel_proxy = tug_hp[k] * dist
            tug_scores.append((arrival, fuel_proxy, k))
        
        tug_scores.sort()

        # Build a team
        selected_tugs = []
        accumulated_hp = 0.0
        for _, _, k in tug_scores:
            selected_tugs.append(k)
            accumulated_hp += tug_hp[k]
            if accumulated_hp >= min_hp: break
            if len(selected_tugs) >= max_tugs_allowed: break
        
        if accumulated_hp < min_hp: continue

        # 3. Search speeds (Transit_To and Service)
        # Transit_From is set to Medium (1) for a balance of speed and fuel
        for l_to in [1, 0, 2]: # Prioritize Medium, then Slow, then Fast
            for l_serv in [1, 0, 2]:
                max_arrival = 0.0
                for k in selected_tugs:
                    lnode, rdy = tug_status[k]
                    max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                
                start_t = max(max_arrival, tw_lower[task_id-1])
                if start_t > tw_upper[task_id-1]: continue
                if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h: continue

                op = InsertTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    positions=[len(sol.routes[k]) for k in selected_tugs],
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(selected_tugs),
                    transit_speeds_from=[1] * len(selected_tugs)
                )

                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Use total cost difference as selection criteria
                        new_cost = get_ps(new_sol)['total_cost']
                        marginal = new_cost - ps['total_cost']
                        if marginal < best_marginal_cost:
                            best_marginal_cost = marginal
                            best_op = op
                except:
                    continue
            
            # Efficiency: if we found a feasible solution for this task at this l_to,
            # don't necessarily need to check more expensive speeds unless marginal cost is high
            if best_op and l_to <= 1: break

    return best_op, {}