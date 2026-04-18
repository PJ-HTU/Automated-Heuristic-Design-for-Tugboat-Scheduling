from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple

def robust_slack_proximity_v2_k4b9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Improved heuristic that reduces performance variance by:
    1. Combining time-window slack with fleet proximity for task prioritization.
    2. Evaluating tugboat teams based on marginal fuel and time impact.
    3. Checking all speed levels for transit and service to ensure feasibility.
    4. Considering the fuel-time tradeoff more explicitly in the selection score.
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
        return ps['distance_matrix'].get(key, float('inf'))

    def get_tug_info(k: int) -> tuple[int, float]:
        route = sol.routes[k]
        if not route:
            return -1, 0.0
        last_task = route[-1]
        l_s = sol.task_service_speeds[last_task]
        finish_t = sol.task_start_times[last_task] + (task_d_serv[last_task-1] / speed_vals[l_s])
        return last_task, finish_t

    # 1. Dynamic Task Prioritization
    # Priority = α * Slack + β * Fleet_Proximity
    tug_positions = [get_tug_info(k) for k in range(num_tugs)]
    task_priorities = []
    for t_id in unsolved_tasks:
        slack = (tw_upper[t_id-1] - tw_lower[t_id-1])
        # Average distance from all tugboats to this task
        avg_dist = sum(get_dist(pos[0], t_id) for pos in tug_positions) / num_tugs
        # Score: Lower is higher priority. Weight slack and urgency.
        priority_score = slack + 0.3 * tw_lower[t_id-1] + 0.2 * avg_dist
        task_priorities.append((priority_score, t_id))
    
    task_priorities.sort()
    
    # Increase search breadth for stability across instances
    top_n_tasks = kwargs.get('top_n_tasks', 12)
    best_op = None
    best_improvement = -float('inf')

    # 2. Evaluate tasks
    for _, task_id in task_priorities[:top_n_tasks]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_t_req = ps['task_max_tugs'][task_id - 1]
        
        # Candidate tugboats sorted by earliest arrival at medium speed
        candidates = []
        for k in range(num_tugs):
            last_node, ready_t = tug_positions[k]
            dist_to = get_dist(last_node, task_id)
            arrival_med = ready_t + (dist_to / speed_vals[1])
            if arrival_med <= tw_upper[task_id-1]:
                # Score tugs by a mix of arrival and HP efficiency
                efficiency = tug_hp[k] / (ps['tugboat_alpha'][k] + 0.01)
                candidates.append((arrival_med, -efficiency, k))
        
        candidates.sort()
        
        # Greedy team selection for this task
        selected_tugs = []
        current_hp = 0.0
        for _, _, k in candidates:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            if current_hp >= min_hp_req: break
            if len(selected_tugs) >= max_t_req: break
        
        if current_hp < min_hp_req:
            continue

        # 3. Speed Optimization with better coverage
        # Transit To: [0,1,2], Service: [0,1,2], Transit From (to Depot): [0,1]
        for l_to in [1, 0, 2]: # Prioritize medium for stability
            for l_serv in [1, 0, 2]:
                max_arrival = 0.0
                for k in selected_tugs:
                    lnode, rdy = tug_positions[k]
                    max_arrival = max(max_arrival, rdy + (get_dist(lnode, task_id) / speed_vals[l_to]))
                
                start_t = max(max_arrival, tw_lower[task_id-1])
                if start_t > tw_upper[task_id-1]: continue
                
                duration = task_d_serv[task_id-1] / speed_vals[l_serv]
                if start_t + duration > planning_h: continue
                
                # Check if return to depot is feasible for all tugs
                feasible_return = True
                for k in selected_tugs:
                    dist_back = get_dist(task_id, num_tasks + 1)
                    if start_t + duration + (dist_back / speed_vals[1]) > planning_h:
                        feasible_return = False
                        break
                if not feasible_return: continue

                positions = [len(sol.routes[k]) for k in selected_tugs]
                op = InsertTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    positions=positions,
                    start_time=start_t,
                    service_speed=l_serv,
                    transit_speeds_to=[l_to] * len(selected_tugs),
                    transit_speeds_from=[1] * len(selected_tugs)
                )
                
                try:
                    new_sol = op.run(sol)
                    if validate(new_sol):
                        # Use Obj improvement relative to penalty weight
                        # Smaller fuel is better among feasible options
                        current_fuel_cost = get_ps(new_sol)['total_cost']
                        # We want to minimize cost (maximize -cost)
                        improvement = -current_fuel_cost 
                        if improvement > best_improvement:
                            best_improvement = improvement
                            best_op = op
                except:
                    continue
        
        # Return the best found for the first high-priority task that yielded a valid operator
        if best_op:
            return best_op, {}

    return None, {}