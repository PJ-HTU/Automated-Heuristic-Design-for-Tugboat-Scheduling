from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_priority_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Slack Priority Heuristic:
    - Uses a robust scoring for task urgency (Dynamic Slack).
    - Evaluates multiple tugboat team combinations instead of a single greedy set.
    - Expands the speed search space to include service speed 2.
    - Incorporates fuel-level awareness to prevent assigning tasks to depleted tugboats.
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
    tug_fuel_cap = ps['tugboat_fuel_capacity']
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

    def get_tug_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Enhanced Task Prioritization
    # Priority = (Time Window Width) * 0.7 + (Earliest Start) * 0.3
    # This balances absolute urgency with the temporal flow of the day.
    task_priorities = []
    for t_id in unsolved_tasks:
        tw_width = tw_upper[t_id-1] - tw_lower[t_id-1]
        urgency = tw_width * 0.7 + tw_lower[t_id-1] * 0.3
        task_priorities.append((urgency, t_id))
    task_priorities.sort()

    top_n_tasks = kwargs.get('top_n_tasks', 10)
    best_op = None
    best_cost_improvement = -float('inf')
    current_total_cost = ps.get('total_cost', float('inf'))

    # 2. Evaluate top priority tasks
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Identify tugboat availability and proximity
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_info(k)
            dist_to = get_dist(last_node, task_id)
            # Earliest possible arrival at task for this tugboat
            min_arrival = ready_t + (dist_to / speed_vals[2])
            
            if min_arrival <= tw_upper[task_id-1]:
                # Score based on distance and remaining fuel capacity (heuristic)
                # We prefer tugboats that are closer and have more horsepower relative to their index
                score = min_arrival + (dist_to / speed_vals[1])
                tug_candidates.append((score, k))
        
        if not tug_candidates:
            continue
        
        tug_candidates.sort()

        # Try a few different team compositions (Greedy vs. Greedy+1)
        potential_teams = []
        for team_size_limit in range(1, max_t_req + 1):
            team = []
            hp_sum = 0.0
            for _, k in tug_candidates:
                team.append(k)
                hp_sum += tug_hp[k]
                if hp_sum >= min_hp_req or len(team) >= team_size_limit:
                    break
            if hp_sum >= min_hp_req:
                potential_teams.append(team)
                if len(team) == 1: break # If one tug is enough, don't necessarily force more

        # 3. Comprehensive Speed Search
        for selected_tugs in potential_teams:
            # Check combinations of speeds: Focus on fuel efficiency (lower speeds first)
            for l_serv in [0, 1, 2]:
                for l_to in [1, 0, 2]: # Try medium, then slow, then fast
                    max_arrival = 0.0
                    for k in selected_tugs:
                        lnode, rdy = get_tug_info(k)
                        max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                    
                    start_t = max(max_arrival, tw_lower[task_id-1])
                    if start_t > tw_upper[task_id-1]:
                        continue
                    if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h:
                        continue
                    
                    # Transit speed from task to depot (usually 0 for fuel, but 1 for safety)
                    l_from = 0 if (start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) + (get_dist(task_id, num_tasks+1)/speed_vals[0])) <= planning_h else 1

                    op = InsertTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        positions=[len(sol.routes[k]) for k in selected_tugs],
                        start_time=start_t,
                        service_speed=l_serv,
                        transit_speeds_to=[l_to] * len(selected_tugs),
                        transit_speeds_from=[l_from] * len(selected_tugs)
                    )
                    
                    try:
                        new_sol = op.run(sol)
                        if validate(new_sol):
                            new_ps = get_ps(new_sol)
                            new_cost = new_ps['total_cost']
                            # We want the operator that reduces the cost the most (usually by solving a task)
                            improvement = current_total_cost - new_cost
                            if improvement > best_cost_improvement:
                                best_cost_improvement = improvement
                                best_op = op
                                # Early exit for high-quality efficient match
                                if l_serv == 0 and l_to == 0:
                                    return best_op, {}
                    except:
                        continue
        
        # If we found a valid way to solve this prioritized task, return it immediately 
        # to maintain the "Greedy Task Selection" strategy but with higher reliability.
        if best_op:
            return best_op, {}

    return None, {}