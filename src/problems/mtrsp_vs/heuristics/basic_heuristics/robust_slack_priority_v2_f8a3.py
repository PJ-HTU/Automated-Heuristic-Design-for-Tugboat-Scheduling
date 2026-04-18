from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_priority_v2_f8a3(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Slack Priority heuristic: 
    1. Uses dynamic slack (TW_Upper - Earliest_Possible_Arrival) for task prioritization.
    2. Evaluates multiple tugboat team configurations.
    3. Optimizes over a wider range of speed levels with a focus on fuel-to-time trade-offs.
    4. Improved tie-breaking using total cost impact.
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
        return ps['distance_matrix'].get(key, 1000.0)

    def get_tug_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Calculate Dynamic Slack for all unsolved tasks
    # Dynamic Slack = tw_upper - max(tw_lower, earliest_arrival_from_any_tug)
    task_metrics = []
    for t_id in unsolved_tasks:
        earliest_arrivals = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_info(k)
            # Use medium speed (index 1) as a baseline for estimating arrival
            arr = ready_t + (get_dist(last_node, t_id) / speed_vals[1])
            earliest_arrivals.append(arr)
        
        best_arrival = min(earliest_arrivals)
        dynamic_slack = tw_upper[t_id-1] - max(tw_lower[t_id-1], best_arrival)
        # Priority: lower slack, then earlier time window lower bound
        task_metrics.append((dynamic_slack, tw_lower[t_id-1], t_id))
    
    task_metrics.sort()

    best_op = None
    best_cost_improvement = float('inf')
    
    # 2. Evaluate top N priority tasks to find the best globally feasible insertion
    top_n = kwargs.get('top_n_tasks', 10)
    for _, _, task_id in task_metrics[:top_n]:
        min_hp = ps['task_min_horsepower'][task_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][task_id - 1]
        
        # Rank tugboats by suitability for THIS task
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_info(k)
            dist = get_dist(last_node, task_id)
            # Cost estimate: time delay + distance
            suitability = ready_t + (dist / speed_vals[1])
            tug_candidates.append((suitability, k))
        tug_candidates.sort()

        # Try different team sizes (from min HP needed to max allowed)
        for team_size in range(1, max_tugs_allowed + 1):
            selected_tugs = []
            current_hp = 0.0
            for _, k in tug_candidates:
                selected_tugs.append(k)
                current_hp += tug_hp[k]
                if len(selected_tugs) == team_size:
                    break
            
            if current_hp < min_hp:
                continue
            
            # 3. Explore Speed Levels (Transit To, Service)
            # Transit levels: 0 (Slow), 1 (Med), 2 (Fast)
            # Service levels: 0 (Slow), 1 (Med), 2 (Fast)
            for l_to in [1, 0, 2]: # Prioritize Medium, then Slow, then Fast
                for l_serv in [0, 1, 2]:
                    max_arrival = 0.0
                    for k in selected_tugs:
                        lnode, rdy = get_tug_info(k)
                        max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                    
                    start_t = max(max_arrival, tw_lower[task_id-1])
                    if start_t > tw_upper[task_id-1]:
                        continue
                    
                    # Check service completion
                    finish_t = start_t + (task_d_serv[task_id-1] / speed_vals[l_serv])
                    if finish_t > planning_h:
                        continue
                    
                    # Basic return-to-depot check for all tugs in team
                    feasible_return = True
                    for k in selected_tugs:
                        if finish_t + (get_dist(task_id, num_tasks + 1) / speed_vals[1]) > planning_h:
                            feasible_return = False
                            break
                    if not feasible_return:
                        continue

                    # Evaluate Insertion
                    try:
                        positions = [len(sol.routes[k]) for k in selected_tugs]
                        op = InsertTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            positions=positions,
                            start_time=start_t,
                            service_speed=l_serv,
                            transit_speeds_to=[l_to] * len(selected_tugs),
                            transit_speeds_from=[1] * len(selected_tugs) # Default return speed
                        )
                        
                        new_sol = op.run(sol)
                        if validate(new_sol):
                            # We want to minimize total cost (fuel + penalties)
                            new_ps = get_ps(new_sol)
                            new_total_cost = new_ps['total_cost']
                            
                            if new_total_cost < best_cost_improvement:
                                best_cost_improvement = new_total_cost
                                best_op = op
                                
                                # Early exit if we find an exceptionally efficient solution
                                if l_to == 0 and l_serv == 0 and team_size == 1:
                                    return best_op, {}
                    except:
                        continue
        
        # If we found a valid insertion for the most urgent task, return it to maintain stability
        if best_op:
            return best_op, {}

    return None, {}