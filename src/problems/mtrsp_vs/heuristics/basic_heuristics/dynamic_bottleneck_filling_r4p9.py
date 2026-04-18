from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def dynamic_bottleneck_filling_r4p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Dynamic Bottleneck Filling Heuristic:
    1. Identifies tasks that are 'hard to satisfy' based on the number of tugboats 
       that can reach them within the time window.
    2. Ranks tugboats by their current 'availability' (remaining time and fuel).
    3. For the most constrained tasks, it forms a team by selecting tugboats 
       that minimize the 'opportunity cost' of their time.
    4. Optimizes service and transit speeds to balance fuel and schedule flexibility.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    get_ps = ps['get_problem_state']

    unsolved = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

    def get_tug_status(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return 0, 0.0
        last_t = route[-1]
        finish_t = sol.task_start_times[last_t] + (ps['task_service_distance'][last_t-1] / speed_vals[sol.task_service_speeds[last_t]])
        return last_t, finish_t

    # 1. Resource Availability: How much 'free time' does each tugboat have?
    tug_availability = []
    for k in range(num_tugs):
        _, finish_t = get_tug_status(k)
        remaining_time = ps['planning_horizon'] - finish_t
        tug_availability.append(remaining_time)

    # 2. Task Difficulty: How many tugboats can reach this task?
    task_difficulty = []
    for t_id in unsolved:
        tw_u = ps['task_time_window_upper'][t_id - 1]
        reachable_count = 0
        potential_tugs = []
        
        for k in range(num_tugs):
            last_node, finish_t = get_tug_status(k)
            d_to = get_dist(last_node, t_id)
            # Earliest arrival at max speed
            if finish_t + (d_to / speed_vals[2]) <= tw_u:
                reachable_count += 1
                potential_tugs.append(k)
        
        # Difficulty is inverse of reachable count, weighted by HP demand
        hp_req = ps['task_min_horsepower'][t_id - 1]
        diff_score = (hp_req / 1000.0) / (reachable_count + 0.1)
        task_difficulty.append({'t_id': t_id, 'diff': diff_score, 'potential': potential_tugs})

    # Sort tasks by difficulty (hardest first)
    task_difficulty.sort(key=lambda x: x['diff'], reverse=True)

    # 3. Try to schedule the difficult tasks
    for task_info in task_difficulty[:10]:
        t_id = task_info['t_id']
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        hp_req = ps['task_min_horsepower'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]
        
        # Candidate tugboats for this task, sorted by 'Opportunity Cost'
        # (Distance to task + finishing time) / HP contribution
        candidates = []
        for k in task_info['potential']:
            last_node, finish_t = get_tug_status(k)
            d_to = get_dist(last_node, t_id)
            hp_k = ps['tugboat_horsepower'][k]
            
            # Score: Prefer tugs that are closer and have more time
            score = (finish_t + (d_to / speed_vals[1])) / hp_k
            candidates.append({'k': k, 'score': score, 'last_node': last_node, 'finish_t': finish_t, 'd_to': d_to})
        
        candidates.sort(key=lambda x: x['score'])

        # Team Selection
        team = []
        current_hp = 0.0
        for cand in candidates:
            team.append(cand)
            current_hp += ps['tugboat_horsepower'][cand['k']]
            if current_hp >= hp_req:
                break
            if len(team) >= ps['task_max_tugs'][t_id - 1]:
                break
        
        if current_hp < hp_req:
            continue

        # 4. Speed and Timing Optimization for the team
        best_task_op = None
        best_task_fuel = float('inf')

        # Try speed levels (l_to, l_serv)
        for l_to in [0, 1, 2]:
            for l_serv in [0, 1]:
                # All tugs must arrive
                max_arr = 0.0
                for member in team:
                    arr = member['finish_t'] + (member['d_to'] / speed_vals[l_to])
                    max_arr = max(max_arr, arr)
                
                start_t = max(max_arr, tw_l)
                if start_t > tw_u:
                    continue
                
                # Check planning horizon
                if start_t + (d_serv / speed_vals[l_serv]) > ps['planning_horizon']:
                    continue

                # Calculate transit from (to depot)
                transit_from_speeds = []
                feasible_team = True
                for member in team:
                    d_from = get_dist(t_id, num_tasks + 1)
                    end_t = start_t + (d_serv / speed_vals[l_serv])
                    if end_t + (d_from / speed_vals[2]) > ps['planning_horizon']:
                        feasible_team = False
                        break
                    transit_from_speeds.append(0) # Default to slow return

                if not feasible_team:
                    continue

                op = InsertTaskOperator(
                    tugboat_ids=[m['k'] for m in team],
                    task_id=t_id,
                    positions=[len(sol.routes[m['k']]) for m in team],
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(team),
                    transit_speeds_from=transit_from_speeds
                )

                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Calculate approximate fuel delta
                        fuel_delta = 0
                        for i, m in enumerate(team):
                            hp_k = ps['tugboat_horsepower'][m['k']]
                            fuel_delta += ps['tugboat_beta'][m['k']] * hp_k * m['d_to'] * (speed_vals[l_to]**2 / 1000.0)
                            fuel_delta += ps['tugboat_alpha'][m['k']] * hp_k * d_serv * (speed_vals[l_serv]**2 / 1000.0)
                        
                        if fuel_delta < best_task_fuel:
                            best_task_fuel = fuel_delta
                            best_task_op = op
                except:
                    continue
        
        if best_task_op:
            return best_task_op, {}

    return None, {}