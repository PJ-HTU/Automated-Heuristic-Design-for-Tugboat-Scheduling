from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def robust_slack_aware_v2_f9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved Slack-Aware heuristic: 
    1. Uses a more robust task priority (Slack + HP Demand).
    2. Employs an 'Efficiency-First' tugboat selection to preserve high-HP assets.
    3. Searches all speed levels for better feasibility in tight time windows.
    4. Evaluates fuel-time tradeoffs more granularly to reduce objective variance.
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
        last_t = route[-1]
        finish_t = sol.task_start_times[last_t] + (task_d_serv[last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        return last_t, finish_t

    # 1. Enhanced Task Priority: Slack, Urgency, and HP Difficulty
    task_priorities = []
    for t_id in unsolved_tasks:
        width = tw_upper[t_id-1] - tw_lower[t_id-1]
        hp_req = ps['task_min_horsepower'][t_id-1]
        # Priority = Slack + 0.3*EarliestStart + 0.1*HPFactor
        # Lower score = higher priority
        priority_score = width + 0.3 * tw_lower[t_id-1] + 0.1 * (hp_req / 1000.0)
        task_priorities.append((priority_score, t_id))
    
    task_priorities.sort()
    top_n = kwargs.get('top_n_tasks', 10)

    best_overall_op = None
    best_overall_cost = float('inf')

    # 2. Evaluate tasks
    for _, task_id in task_priorities[:top_n]:
        min_hp = ps['task_min_horsepower'][task_id-1]
        max_tugs = ps['task_max_tugs'][task_id-1]
        
        # Pre-calculate tugboat readiness and suitability
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_t = get_tug_info(k)
            dist = get_dist(last_node, task_id)
            # Travel time at medium speed (index 1) as a baseline
            est_arrival = ready_t + (dist / speed_vals[1])
            
            if est_arrival > tw_upper[task_id-1] + 2.0: # Heuristic pruning
                continue
                
            # Fitness: prioritize tugs that fit HP requirements well (avoid overkill)
            hp_fit = tug_hp[k] / min_hp if min_hp > 0 else 1.0
            tug_candidates.append({
                'id': k,
                'ready_t': ready_t,
                'last_node': last_node,
                'dist': dist,
                'hp': tug_hp[k],
                'score': est_arrival * 0.7 + hp_fit * 0.3
            })
        
        if not tug_candidates:
            continue
            
        tug_candidates.sort(key=lambda x: x['score'])

        # Try to build a valid team
        selected_tugs = []
        accumulated_hp = 0.0
        for cand in tug_candidates:
            selected_tugs.append(cand)
            accumulated_hp += cand['hp']
            if accumulated_hp >= min_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        if accumulated_hp < min_hp:
            continue

        tug_ids = [t['id'] for t in selected_tugs]
        
        # 3. Comprehensive Speed Search (Service and Transit)
        # We check combinations to find the most fuel-efficient feasible setup
        for l_serv in [0, 1, 2]:
            for l_to in [0, 1, 2]:
                # Calculate earliest start based on the whole team
                arrival_times = []
                for cand in selected_tugs:
                    arr = cand['ready_t'] + (cand['dist'] / speed_vals[l_to])
                    arrival_times.append(arr)
                
                start_t = max(max(arrival_times), tw_lower[task_id-1])
                
                # Basic feasibility check
                if start_t > tw_upper[task_id-1]: continue
                if start_t + (task_d_serv[task_id-1] / speed_vals[l_serv]) > planning_h: continue
                
                op = InsertTaskOperator(
                    tugboat_ids=tug_ids,
                    task_id=task_id,
                    positions=[len(sol.routes[k]) for k in tug_ids],
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(tug_ids),
                    transit_speeds_from=[0] * len(tug_ids) # Return to depot slowly to save fuel
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        new_stats = get_ps(new_sol)
                        new_cost = new_stats['total_cost']
                        if new_cost < best_overall_cost:
                            best_overall_cost = new_cost
                            best_overall_op = op
                            # If very efficient (slow speeds), we can terminate early
                            if l_serv == 0 and l_to == 0:
                                return best_overall_op, {}
                except:
                    continue
        
        # If we found an operator for the highest priority task that is reasonably good, return it
        if best_overall_op:
            return best_overall_op, {}

    return None, {}