from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_slack_priority_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Improved TimeWindowSlackPriority: 
    1. Uses a more robust urgency metric (Dynamic Slack) considering tugboat locations.
    2. Evaluates multiple team compositions (Closest vs. Most Efficient).
    3. Optimizes transit speeds individually per tugboat to minimize fuel while meeting start times.
    4. Enhanced speed level search including high-speed options for feasibility.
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
        return ps['distance_matrix'].get(key, 9999.0)

    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_t = route[-1]
        finish_t = sol.task_start_times[last_t] + (task_d_serv[last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        return last_t, finish_t

    # Pre-calculate tugboat states
    tug_states = [get_tug_info(k) for k in range(num_tugs)]

    # 1. Dynamic Urgency Scoring
    task_priorities = []
    for t_id in unsolved_tasks:
        # Minimum time to reach this task from any available tugboat
        min_travel_time = min([(get_dist(tug_states[k][0], t_id) / speed_vals[2]) for k in range(num_tugs)])
        earliest_possible = min([max(tug_states[k][1] + min_travel_time, tw_lower[t_id-1]) for k in range(num_tugs)])
        
        # Slack is how much we can delay start before missing window
        dynamic_slack = tw_upper[t_id-1] - earliest_possible
        # Priority: Low slack first, tie-break with lower bound
        task_priorities.append((dynamic_slack, tw_lower[t_id-1], t_id))
    
    task_priorities.sort()

    best_op = None
    best_cost = float('inf')
    
    # 2. Evaluate top candidates
    top_n = kwargs.get('top_n_tasks', 10)
    for _, _, task_id in task_priorities[:top_n]:
        min_hp = ps['task_min_horsepower'][task_id - 1]
        max_tugs = ps['task_max_tugs'][task_id - 1]
        
        # Try two team strategies: 1. Closest 2. Smallest Capable (to save big tugs)
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = tug_states[k]
            dist = get_dist(last_node, task_id)
            tug_candidates.append({
                'id': k,
                'dist': dist,
                'ready': ready_t,
                'hp': tug_hp[k]
            })
        
        # Strategy 1: Closest
        strat_closest = sorted(tug_candidates, key=lambda x: x['ready'] + (x['dist'] / speed_vals[1]))
        
        # Strategy 2: HP Efficient (enough HP but not overkill)
        strat_efficient = sorted(tug_candidates, key=lambda x: (x['hp'], x['dist']))

        for strategy in [strat_closest, strat_efficient]:
            selected_tugs = []
            curr_hp = 0.0
            for tug in strategy:
                selected_tugs.append(tug)
                curr_hp += tug['hp']
                if curr_hp >= min_hp or len(selected_tugs) >= max_tugs:
                    break
            
            if curr_hp < min_hp: continue
            
            t_ids = [t['id'] for t in selected_tugs]
            
            # 3. Speed Optimization
            # Try all service speeds; transit speed is calculated to be the slowest feasible
            for l_serv in [0, 1, 2]:
                # Earliest start time across the whole team using max speed
                team_arrival_max_speed = 0.0
                for t_info in selected_tugs:
                    arrival = t_info['ready'] + (t_info['dist'] / speed_vals[2])
                    team_arrival_max_speed = max(team_arrival_max_speed, arrival)
                
                actual_start = max(team_arrival_max_speed, tw_lower[task_id-1])
                
                if actual_start > tw_upper[task_id-1]: continue
                if actual_start + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h: continue

                # Determine best transit speed for each tugboat individually
                transit_speeds_to = []
                for t_info in selected_tugs:
                    best_l_to = 2
                    for l_test in [0, 1, 2]:
                        if t_info['ready'] + (t_info['dist'] / speed_vals[l_test]) <= actual_start + 1e-6:
                            best_l_to = l_test
                            break
                    transit_speeds_to.append(best_l_to)

                op = InsertTaskOperator(
                    tugboat_ids=t_ids,
                    task_id=task_id,
                    positions=[len(sol.routes[k]) for k in t_ids],
                    start_time=actual_start,
                    service_speed=l_serv,
                    transit_speeds_to=transit_speeds_to,
                    transit_speeds_from=[0] * len(t_ids) # Default to fuel-saving return
                )

                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Use a composite score: Objective + bias for earlier completion to keep future options open
                        stats = get_ps(new_sol)
                        score = stats['total_cost'] - (planning_h - actual_start) * 0.1
                        if score < best_cost:
                            best_cost = score
                            best_op = op
                except:
                    continue
            
            if best_op: break # Found a feasible team for this task
        if best_op: break

    return best_op, {}