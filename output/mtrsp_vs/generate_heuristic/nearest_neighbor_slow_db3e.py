from src.problems.mtrsp_vs.components import *

def nearest_neighbor_slow_db3e(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator | None, dict]:
    """Nearest Neighbor Slow heuristic: Constructs/repairs solutions by greedily appending the closest feasible unassigned task to tugboat routes.
    Prioritizes single-tug assignments where a single tugboat's HP meets task_min_horsepower. Falls back to multi-tug only for tasks where no single tug suffices (task_min_horsepower > max tug HP).
    Uses slowest speeds (l=0) by default for fuel savings; tries escalating transit/service speeds (slow-first order) only as needed for TW/horizon/fuel feasibility (checked via validation_solution).
    Selects globally nearest feasible append: min distance for single-tug, min average distance for multi-tug combos.
    Works on any partial/empty valid current_solution. Returns single best AppendTaskOperator for next step (applied repeatedly in loop for full construction).
    No operator if no unassigned tasks or no feasible append (e.g., all routes fuel/time saturated).

    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - 'current_solution' (Solution): Current partial/empty solution.
            - 'num_tasks' (int): Number of tasks (nodes 1 to num_tasks).
            - 'num_tugboats' (int): Number of tugboats (0 to num_tugboats-1).
            - 'task_max_tugs' (list[int]): Max tugs per task s (index s-1).
            - 'task_min_horsepower' (list[float]): Min HP required per task s (index s-1).
            - 'task_time_window_lower' (list[float]): TW lower bound a_s per task (index s-1).
            - 'task_time_window_upper' (list[float]): TW upper bound b_s per task (index s-1).
            - 'task_service_distance' (list[float]): Service dist d_s per task (index s-1).
            - 'tugboat_horsepower' (list[float]): HP_k per tugboat k.
            - 'speed_values' (list[float]): v_l [6.0, 10.0, 15.0] for l=0,1,2.
            - 'distance_matrix' (dict[str, float]): Distances {'0_j', 'i_j', 'i_{n+1}'}.
            - 'planning_horizon' (float): T^max (24.0).
            - 'validation_solution' (callable): Validates a Solution -> bool.
        algorithm_data (dict): Unused.
        **kwargs: No hyperparameters; all defaults internal (slow speed=0 preferred).

    Returns:
        AppendTaskOperator | None: Best feasible next append (single/multi-tug, slow speeds), or None if impossible.
        dict: {} (no algorithm_data updates).
    """
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_distance = problem_state['task_service_distance']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    distance_matrix = problem_state['distance_matrix']
    planning_horizon = problem_state['planning_horizon']
    validation_solution = problem_state['validation_solution']

    solved_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unassigned_tasks:
        return None, {}

    # Current position/time after last task exit (or depot start at 0)
    tug_from_nodes = [-1] * num_tugboats
    tug_from_times = [0.0] * num_tugboats
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        if route:
            last_task = route[-1]
            start_t = current_solution.task_start_times[last_task]
            serv_l = current_solution.task_service_speeds[last_task]
            serv_dist = task_service_distance[last_task - 1]
            serv_time = serv_dist / speed_values[serv_l]
            tug_from_times[k] = start_t + serv_time
            tug_from_nodes[k] = last_task

    depot_end = num_tasks + 1
    max_tug_hp = max(tugboat_horsepower) if tugboat_horsepower else 0.0

    def get_distance(from_node: int, to_node: int) -> float:
        if from_node == -1:
            key = f'0_{to_node}'
        elif to_node == depot_end:
            key = f'{from_node}_{depot_end}'
        else:
            key = f'{from_node}_{to_node}'
        return distance_matrix.get(key, float('inf'))

    def compute_earliest_start(tug_ids: list[int], task: int, to_l: int, serv_l: int) -> float | None:
        max_arrival = 0.0
        for k in tug_ids:
            from_node = tug_from_nodes[k]
            from_time = tug_from_times[k]
            dist = get_distance(from_node, task)
            if dist == float('inf'):
                return None
            transit_time = dist / speed_values[to_l]
            arrival = from_time + transit_time
            max_arrival = max(max_arrival, arrival)
        tw_lower = task_time_window_lower[task - 1]
        tw_upper = task_time_window_upper[task - 1]
        serv_time = task_service_distance[task - 1] / speed_values[serv_l]
        estart = max(max_arrival, tw_lower)
        if estart > tw_upper + 1e-6 or estart + serv_time > planning_horizon + 1e-6:
            return None
        return estart

    best_op = None
    best_metric = float('inf')

    # Phase 1: Single-tug nearest (prefer if HP sufficient)
    for k in range(num_tugboats):
        hp_k = tugboat_horsepower[k]
        for task in unassigned_tasks:
            min_hp = task_min_horsepower[task - 1]
            if hp_k < min_hp or task_max_tugs[task - 1] < 1:
                continue
            dist = get_distance(tug_from_nodes[k], task)
            if dist == float('inf'):
                continue
            # Slow speeds first
            found_feasible = False
            for to_l in range(3):
                for serv_l in range(3):
                    from_l = 0
                    start_time = compute_earliest_start([k], task, to_l, serv_l)
                    if start_time is not None:
                        op = AppendTaskOperator(
                            tugboat_ids=k,
                            task_id=task,
                            start_time=start_time,
                            service_speed=serv_l,
                            transit_speeds_to=to_l,
                            transit_speeds_from=from_l
                        )
                        new_sol = op.run(current_solution)
                        if validation_solution(new_sol):
                            if dist < best_metric:
                                best_metric = dist
                                best_op = op
                            found_feasible = True
                            break  # serv_l
                if found_feasible:
                    break  # to_l

    # Phase 2: Multi-tug only if no single feasible, for HP-insufficient tasks
    if best_op is None:
        for task in unassigned_tasks:
            min_hp = task_min_horsepower[task - 1]
            if min_hp <= max_tug_hp or task_max_tugs[task - 1] < 2:
                continue
            # Candidate tugs by dist asc
            tug_cands = []
            for k in range(num_tugboats):
                dist_k = get_distance(tug_from_nodes[k], task)
                if dist_k < float('inf'):
                    tug_cands.append((dist_k, tugboat_horsepower[k], k))
            if len(tug_cands) < 2:
                continue
            tug_cands.sort(key=lambda x: x[0])
            # Greedy nearest + HP pack minimal set
            selected_tugs = []
            sum_hp = 0.0
            for dist_k, hp_k, k in tug_cands:
                if len(selected_tugs) >= task_max_tugs[task - 1]:
                    break
                selected_tugs.append(k)
                sum_hp += hp_k
                if sum_hp >= min_hp:
                    break
            if sum_hp >= min_hp and len(selected_tugs) <= task_max_tugs[task - 1]:
                tug_ids = sorted(selected_tugs)
                avg_dist = sum(get_distance(tug_from_nodes[kk], task) for kk in tug_ids) / len(tug_ids)
                # Slow first
                found_feasible = False
                for to_l in range(3):
                    for serv_l in range(3):
                        from_l = 0
                        start_time = compute_earliest_start(tug_ids, task, to_l, serv_l)
                        if start_time is not None:
                            op = AppendTaskOperator(
                                tugboat_ids=tug_ids,
                                task_id=task,
                                start_time=start_time,
                                service_speed=serv_l,
                                transit_speeds_to=to_l,
                                transit_speeds_from=from_l
                            )
                            new_sol = op.run(current_solution)
                            if validation_solution(new_sol):
                                if avg_dist < best_metric:
                                    best_metric = avg_dist
                                    best_op = op
                                found_feasible = True
                                break
                    if found_feasible:
                        break

    return best_op, {}