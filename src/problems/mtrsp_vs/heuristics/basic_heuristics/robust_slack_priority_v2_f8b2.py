from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_slack_priority_v2_f8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved Slack Priority Heuristic:
    1. Calculates dynamic slack based on current tugboat availability.
    2. Explores multiple tugboat team compositions for multi-tug tasks.
    3. Evaluates a wider range of speed profiles with a fuel-efficiency bias.
    4. Incorporates a return-to-depot lookahead to prevent late-horizon infeasibility.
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
        v_s = sol.task_service_speeds[last_t]
        finish_t = sol.task_start_times[last_t] + (task_d_serv[last_t-1] / speed_vals[v_s])
        return last_t, finish_t

    # Pre-calculate tugboat states
    tug_states = [get_tug_info(k) for k in range(num_tugs)]

    # 1. Improved Task Prioritization (Dynamic Slack)
    task_metrics = []
    for t_id in unsolved_tasks:
        # Estimate earliest possible arrival across all tugboats at medium speed
        arrivals = [t_state[1] + (get_dist(t_state[0], t_id) / speed_vals[1]) for t_state in tug_states]
        best_arrival = min(arrivals)
        
        # Dynamic slack: time remaining before we MUST start
        dyn_slack = tw_upper[t_id-1] - max(best_arrival, tw_lower[t_id-1])
        # Urgency: how early this task is relative to others
        urgency = tw_lower[t_id-1] / planning_h
        
        # Score: Lower slack is higher priority; tie-break with urgency
        task_metrics.append((dyn_slack, urgency, t_id))
    
    task_metrics.sort() # Smallest slack first

    best_op = None
    best_score = float('inf')
    
    # Selection parameters
    top_n_tasks = kwargs.get('top_n_tasks', 5)
    
    # 2. Evaluate Tasks
    for _, _, task_id in task_metrics[:top_n_tasks]:
        min_hp = ps['task_min_horsepower'][task_id-1]
        max_tugs_allowed = ps['task_max_tugs'][task_id-1]
        
        # Rank tugboats for this specific task
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = tug_states[k]
            d_to = get_dist(last_node, task_id)
            # Cost estimate: Time to arrive + fuel coefficient impact
            est_arrival = ready_t + (d_to / speed_vals[1])
            if est_arrival <= tw_upper[task_id-1]:
                tug_candidates.append((est_arrival, k))
        
        tug_candidates.sort()

        # Try building a team
        team = []
        team_hp = 0.0
        for _, k in tug_candidates:
            team.append(k)
            team_hp += tug_hp[k]
            if team_hp >= min_hp:
                break
            if len(team) >= max_tugs_allowed:
                break
        
        if team_hp < min_hp:
            continue

        # 3. Speed Profile Search (Transit To, Service)
        # We prioritize slower speeds for fuel, but check fast if needed for feasibility
        for v_serv in [0, 1, 2]:
            for v_to in [1, 0, 2]: # Try medium, then slow, then fast
                # Calculate team start time (synchronized)
                latest_arrival = 0.0
                for k in team:
                    lnode, rdy = tug_states[k]
                    latest_arrival = max(latest_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[v_to]))
                
                start_t = max(latest_arrival, tw_lower[task_id-1])
                
                # Basic feasibility
                if start_t > tw_upper[task_id-1]: continue
                serv_duration = task_d_serv[task_id-1] / speed_vals[v_serv]
                if start_t + serv_duration > planning_h: continue
                
                # Transit from: check if return to depot is possible (at medium speed)
                d_back = get_dist(task_id, num_tasks + 1)
                if start_t + serv_duration + (d_back / speed_vals[1]) > planning_h:
                    continue

                # Create Operator
                op = InsertTaskOperator(
                    tugboat_ids=team,
                    task_id=task_id,
                    positions=[len(sol.routes[k]) for k in team],
                    start_time=start_t,
                    service_speed=v_serv,
                    transit_speeds_to=[v_to] * len(team),
                    transit_speeds_from=[1] * len(team) # Default return
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        res = get_ps(new_sol)
                        # Score includes total cost and a penalty for using too much time
                        score = res['total_cost'] + (start_t * 10.0) 
                        if score < best_score:
                            best_score = score
                            best_op = op
                            # If we found a very efficient solution for an urgent task, take it
                            if v_to <= 1 and v_serv == 0:
                                return best_op, {}
                except:
                    continue
        
        if best_op:
            return best_op, {}

    return None, {}