from src.problems.mtrsp_vs.components import *

def earliest_time_window_first_026f(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Earliest Time Window First constructive heuristic. Builds solutions step-by-step by repeatedly selecting the unassigned
    task with the earliest lower time window bound (ascending task_time_window_lower). For the selected task, computes
    a score for each tugboat as distance from its current position (last task or depot) to the task entrance plus
    lambda_fuel_weight * (current fuel used / capacity). Sorts tugboats by ascending score then descending HP.
    Greedily selects the minimal prefix of tugboats meeting the task's min horsepower demand and <= max_tugs.
    Projects arrivals, fuel usage (accounting for replacing old return-to-depot arc), and proposed shared start time.
    If feasible (HP met, fuel cap not exceeded post-add, start_time in TW, finish <= planning_horizon, new sol valid),
    returns AppendTaskOperator to append the task to those tugboats' route ends with fixed speeds and computed start_time.
    Loops over candidate tasks in TW order, returns operator for the first feasible one. If no feasible task (e.g., all
    assigned, no tug combo meets HP/fuel/time), returns None, {}.

    This heuristic prioritizes time-urgent tasks and fuel-efficient/low-distance tugboats, suitable for tight TWs and
    fuel-constrained instances.

    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - 'current_solution' (Solution): Current (partial) solution to extend.
            - 'num_tasks' (int): Number of tasks.
            - 'num_tugboats' (int): Number of tugboats.
            - 'task_max_tugs' (list[int]): Max tugs per task. Length: num_tasks.
            - 'task_min_horsepower' (list[float]): Min HP per task. Length: num_tasks.
            - 'task_time_window_lower' (list[float]): Lower TW bounds. Length: num_tasks.
            - 'task_time_window_upper' (list[float]): Upper TW bounds. Length: num_tasks.
            - 'task_service_distance' (list[float]): Service distances. Length: num_tasks.
            - 'tugboat_horsepower' (list[float]): HP per tugboat. Length: num_tugboats.
            - 'tugboat_fuel_capacity' (list[float]): Fuel cap per tugboat. Length: num_tugboats.
            - 'tugboat_alpha' (list[float]): Service fuel coeff per tugboat.
            - 'tugboat_beta' (list[float]): Transit fuel coeff per tugboat.
            - 'speed_values' (list[float]): Speeds per level [6.0,10.0,15.0].
            - 'distance_matrix' (dict[str,float]): Sparse distances.
            - 'planning_horizon' (float): Max time T^max.
            - 'validation_solution' (callable): Validates new solution.
        algorithm_data (dict): Not used in this algorithm.
        **kwargs: Hyper-parameters (all have defaults):
            - lambda_fuel_weight (float, default=10.0): Weight for fuel fraction in tug score (dist + lambda * fuel_frac).
            - service_speed_level (int, default=0): Service speed (slow).
            - transit_speed_to_level (int, default=1): Speed to task (medium).
            - transit_speed_from_level (int, default=1): Speed from task (medium).

    Returns:
        AppendTaskOperator or None: Operator for the next best append move if feasible, else None.
        dict: {} (no updates to algorithm_data).
    """
    lambda_fuel_weight = kwargs.get('lambda_fuel_weight', 10.0)
    service_speed_level = kwargs.get('service_speed_level', 0)
    transit_speed_to_level = kwargs.get('transit_speed_to_level', 1)
    transit_speed_from_level = kwargs.get('transit_speed_from_level', 1)

    ps = problem_state
    sol = ps['current_solution']
    n_tasks = ps['num_tasks']
    n_tugs = ps['num_tugboats']
    depot_in = n_tasks + 1
    speed_values = ps['speed_values']
    validate_sol = ps['validation_solution']

    def get_distance(i: int, j: int) -> float:
        if i == 0:
            key = f'0_{j}'
        elif j == depot_in:
            key = f'{i}_{depot_in}'
        else:
            key = f'{i}_{j}'
        return ps['distance_matrix'][key]

    def get_last_node(k: int) -> int:
        route = sol.routes[k]
        return -1 if not route else route[-1]

    def compute_ready_time(k: int) -> float:
        route = sol.routes[k]
        if not route:
            return 0.0
        cum_time = 0.0
        prev_node = 0
        for task in route:
            dist = get_distance(prev_node, task)
            arc_key = (k, prev_node, task)
            l_trans = sol.transit_speeds.get(arc_key, 1)
            v_trans = speed_values[l_trans]
            t_trans = dist / v_trans if v_trans > 0 else float('inf')
            arrival = cum_time + t_trans
            l_serv = sol.task_service_speeds.get(task, 1)
            v_serv = speed_values[l_serv]
            service_t = ps['task_service_distance'][task - 1] / v_serv if v_serv > 0 else float('inf')
            start_t = sol.task_start_times.get(task, 0.0)
            finish = max(arrival, start_t) + service_t
            cum_time = finish
            prev_node = task
        return cum_time

    def compute_fuel_used(k: int) -> float:
        route = sol.routes[k]
        if not route:
            return 0.0
        alpha_k = ps['tugboat_alpha'][k]
        beta_k = ps['tugboat_beta'][k]
        hp_k = ps['tugboat_horsepower'][k]
        total_fuel = 0.0
        prev_node = 0
        for task in route:
            # transit to task
            dist_to = get_distance(prev_node, task)
            arc_to = (k, prev_node, task)
            l_to = sol.transit_speeds.get(arc_to, 1)
            v_to = speed_values[l_to]
            rho_to = (v_to ** 2) / 1000.0
            total_fuel += beta_k * hp_k * dist_to * rho_to
            # service
            l_serv = sol.task_service_speeds.get(task, 1)
            v_serv = speed_values[l_serv]
            rho_serv = (v_serv ** 2) / 1000.0
            d_serv = ps['task_service_distance'][task - 1]
            total_fuel += alpha_k * hp_k * d_serv * rho_serv
            prev_node = task
        # return to depot
        last_task = route[-1]
        dist_back = get_distance(last_task, depot_in)
        arc_back = (k, last_task, depot_in)
        l_back = sol.transit_speeds.get(arc_back, 1)
        v_back = speed_values[l_back]
        rho_back = (v_back ** 2) / 1000.0
        total_fuel += beta_k * hp_k * dist_back * rho_back
        return total_fuel

    # precompute per tug
    ready_times = [compute_ready_time(k) for k in range(n_tugs)]
    fuel_useds = [compute_fuel_used(k) for k in range(n_tugs)]
    last_nodes = [get_last_node(k) for k in range(n_tugs)]

    # unassigned tasks
    unassigned_tasks = [
        t for t in range(1, n_tasks + 1)
        if t not in sol.task_tugboats or len(sol.task_tugboats[t]) == 0
    ]
    if not unassigned_tasks:
        return None, {}

    # sort by ascending TW lower
    candidates = sorted(unassigned_tasks, key=lambda t: ps['task_time_window_lower'][t - 1])

    v_serv = speed_values[service_speed_level]
    rho_serv = (v_serv ** 2) / 1000.0
    v_to = speed_values[transit_speed_to_level]
    rho_to_base = (v_to ** 2) / 1000.0
    v_from = speed_values[transit_speed_from_level]
    rho_from_base = (v_from ** 2) / 1000.0

    for task in candidates:
        min_hp_req = ps['task_min_horsepower'][task - 1]
        max_tugs_req = ps['task_max_tugs'][task - 1]
        tw_lower = ps['task_time_window_lower'][task - 1]
        tw_upper = ps['task_time_window_upper'][task - 1]
        service_dist = ps['task_service_distance'][task - 1]
        service_t_task = service_dist / v_serv if v_serv > 0 else float('inf')

        # tug candidates scores
        tug_cands = []
        for k in range(n_tugs):
            last_k = last_nodes[k]
            from_node_k = 0 if last_k == -1 else last_k
            dist_to_k = get_distance(from_node_k, task)
            fuel_frac_k = fuel_useds[k] / ps['tugboat_fuel_capacity'][k] if ps['tugboat_fuel_capacity'][k] > 0 else 0.0
            score_k = dist_to_k + lambda_fuel_weight * fuel_frac_k
            hp_k_score = ps['tugboat_horsepower'][k]
            tug_cands.append((score_k, -hp_k_score, k))  # asc score, desc HP
        tug_cands.sort()

        # greedy minimal set
        selected_tugs = []
        cum_hp = 0.0
        i = 0
        while i < len(tug_cands) and len(selected_tugs) < max_tugs_req:
            _, _, k = tug_cands[i]
            selected_tugs.append(k)
            cum_hp += ps['tugboat_horsepower'][k]
            if cum_hp >= min_hp_req:
                break
            i += 1
        if cum_hp < min_hp_req:
            continue

        # check feasibility
        projected_arrivals = []
        feasible = True
        delta_fuels = []
        for k in selected_tugs:
            last_k = last_nodes[k]
            from_node_k = 0 if last_k == -1 else last_k
            dist_to_k = get_distance(from_node_k, task)
            t_to_k = dist_to_k / v_to if v_to > 0 else float('inf')
            arrival_k = ready_times[k] + t_to_k
            projected_arrivals.append(arrival_k)

            # old return fuel to subtract
            old_return_fuel = 0.0
            if last_k != -1:  # non-empty
                dist_old_back = get_distance(last_k, depot_in)
                arc_old_back = (k, last_k, depot_in)
                l_old_back = sol.transit_speeds.get(arc_old_back, 1)
                v_old_back = speed_values[l_old_back]
                rho_old_back = (v_old_back ** 2) / 1000.0
                old_return_fuel = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * dist_old_back * rho_old_back

            # new fuels
            alpha_k = ps['tugboat_alpha'][k]
            beta_k = ps['tugboat_beta'][k]
            hp_k = ps['tugboat_horsepower'][k]
            fuel_to_k = beta_k * hp_k * dist_to_k * rho_to_base
            fuel_serv_k = alpha_k * hp_k * service_dist * rho_serv
            dist_from_task = get_distance(task, depot_in)
            fuel_from_k = beta_k * hp_k * dist_from_task * rho_from_base
            fuel_add_net_k = fuel_to_k + fuel_serv_k + fuel_from_k - old_return_fuel
            projected_fuel_k = fuel_useds[k] + fuel_add_net_k
            cap_k = ps['tugboat_fuel_capacity'][k]
            if projected_fuel_k > cap_k + 1e-6:
                feasible = False
                break

        if not feasible:
            continue

        max_arrival = max(projected_arrivals) if projected_arrivals else 0.0
        start_time = max(tw_lower, max_arrival)
        if start_time > tw_upper + 1e-6:
            continue
        finish_time = start_time + service_t_task
        if finish_time > ps['planning_horizon'] + 1e-6:
            continue

        # create operator
        op = AppendTaskOperator(
            tugboat_ids=selected_tugs,
            task_id=task,
            start_time=start_time,
            service_speed=service_speed_level,
            transit_speeds_to=[transit_speed_to_level] * len(selected_tugs),
            transit_speeds_from=[transit_speed_from_level] * len(selected_tugs)
        )
        # validate
        new_sol = op.run(sol)
        if validate_sol(new_sol):
            return op, {}
        # else try next task

    return None, {}