from src.problems.mtrsp_vs.components import *
def high_horsepower_demand_first_2f04(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    HighHorsepowerDemandFirst heuristic: Constructively appends the unsolved task with the highest minimum horsepower demand.
    Selects the minimal number of strongest candidate tugboats (greedy knapsack-style) that meet the HP requirement.
    Uses slowest feasible uniform transit speed to the task (slow/medium/fast trial order) for fuel savings,
    slow service speed, slow transit from task to depot. Computes feasible start time as max(TW lower, max tug arrivals).
    Checks approximate time/fuel feasibility before creating operator, then validates the new solution.
    No hyper-parameters required in kwargs (all defaults internal).
    No algorithm_data updates or requirements.

    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - 'current_solution' (Solution): Current partial/empty solution to extend.
            - 'num_tasks' (int): Number of tasks.
            - 'num_tugboats' (int): Number of tugboats.
            - 'task_min_horsepower' (list[float]): Min HP per task.
            - 'task_max_tugs' (list[int]): Max tugs per task.
            - 'task_time_window_lower' (list[float]): TW lower bounds.
            - 'task_time_window_upper' (list[float]): TW upper bounds.
            - 'task_service_distance' (list[float]): Service distances.
            - 'tugboat_horsepower' (list[float]): Tug HP.
            - 'tugboat_fuel_capacity' (list[float]): Tug fuel caps.
            - 'tugboat_alpha' (list[float]): Service fuel coeffs.
            - 'tugboat_beta' (list[float]): Transit fuel coeffs.
            - 'speed_values' (list[float]): Speeds [6,10,15].
            - 'distance_matrix' (dict[str,float]): Distances.
            - 'planning_horizon' (float): Time horizon (24h).
            - 'validation_solution' (callable): Validates solutions.

    Returns:
        AppendTaskOperator: Operator to append the selected task to selected tugs with feasible speeds/times, if valid.
        dict: Empty dict (no algorithm_data updates).

        Returns (None, {}) if no unsolved tasks, no feasible tug set, or no speed makes new solution valid.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    validate = ps['validation_solution']

    # Identify unsolved tasks (no tugboats assigned yet)
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved_tasks:
        return None, {}

    # Select task with highest min HP demand
    task_id = max(unsolved_tasks, key=lambda t: ps['task_min_horsepower'][t - 1])

    min_hp = ps['task_min_horsepower'][task_id - 1]
    max_tugs_task = ps['task_max_tugs'][task_id - 1]

    def get_distance(from_node: int, to_node: int) -> float:
        if from_node <= 0:  # depot start
            key = f"0_{to_node}"
        elif to_node == num_tasks + 1:
            key = f"{from_node}_{num_tasks + 1}"
        else:
            key = f"{from_node}_{to_node}"
        return ps['distance_matrix'][key]

    def compute_tug_stats(tug_id: int) -> tuple[float, float]:
        """Compute current end time and total fuel used for a tugboat (including return to depot)."""
        route = sol.routes[tug_id]
        if not route:
            return 0.0, 0.0
        current_time = 0.0
        current_fuel = 0.0
        prev_node = -1  # depot start
        for task in route:
            # Transit to task
            l_trans_key = (tug_id, prev_node, task)
            l_trans = sol.transit_speeds.get(l_trans_key, 1)
            dist_trans = get_distance(prev_node, task)
            v_trans = ps['speed_values'][l_trans]
            t_trans = dist_trans / v_trans if v_trans > 0 else 0.0
            arrival = current_time + t_trans
            tau_task = sol.task_start_times[task]
            service_l = sol.task_service_speeds[task]
            service_dist = ps['task_service_distance'][task - 1]
            v_serv = ps['speed_values'][service_l]
            service_t = service_dist / v_serv if v_serv > 0 else 0.0
            current_time = max(arrival, tau_task) + service_t
            # Fuel transit
            rho_trans = (v_trans ** 2) / 1000.0
            fuel_trans = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * dist_trans * rho_trans
            # Fuel service
            rho_serv = (v_serv ** 2) / 1000.0
            fuel_serv = ps['tugboat_alpha'][tug_id] * ps['tugboat_horsepower'][tug_id] * service_dist * rho_serv
            current_fuel += fuel_trans + fuel_serv
            prev_node = task
        # Return to depot
        l_ret_key = (tug_id, prev_node, num_tasks)
        l_ret = sol.transit_speeds.get(l_ret_key, 1)
        dist_ret = get_distance(prev_node, num_tasks + 1)
        v_ret = ps['speed_values'][l_ret]
        t_ret = dist_ret / v_ret if v_ret > 0 else 0.0
        current_time += t_ret
        rho_ret = (v_ret ** 2) / 1000.0
        fuel_ret = ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id] * dist_ret * rho_ret
        current_fuel += fuel_ret
        return current_time, current_fuel

    # Candidate tugs: feasible current state (time/fuel ok)
    candidate_tugs = []
    for k in range(num_tugs):
        end_t, fuel_u = compute_tug_stats(k)
        fuel_cap_k = ps['tugboat_fuel_capacity'][k]
        horizon = ps['planning_horizon']
        if end_t <= horizon and fuel_u <= fuel_cap_k:
            candidate_tugs.append(k)

    if not candidate_tugs:
        return None, {}

    # Sort candidates by HP descending (strongest first)
    tug_cands = sorted(candidate_tugs, key=lambda k: ps['tugboat_horsepower'][k], reverse=True)

    # Greedy select minimal strongest tugs to meet HP demand
    selected = []
    hp_sum = 0.0
    for k in tug_cands:
        if len(selected) >= max_tugs_task:
            break
        selected.append(k)
        hp_sum += ps['tugboat_horsepower'][k]
        if hp_sum >= min_hp:
            break
    else:
        # Cannot meet HP demand with available tugs
        return None, {}

    # Now try slowest to fastest uniform transit_to speed
    service_speed = 0  # slow service
    service_dist_s = ps['task_service_distance'][task_id - 1]
    v_serv = ps['speed_values'][service_speed]
    service_t = service_dist_s / v_serv if v_serv > 0 else 0.0
    dist_from_s = get_distance(task_id, num_tasks + 1)
    v_from_s = ps['speed_values'][0]
    rho_from_s = (v_from_s ** 2) / 1000.0

    tw_l = ps['task_time_window_lower'][task_id - 1]
    tw_u = ps['task_time_window_upper'][task_id - 1]
    horizon = ps['planning_horizon']

    for l_to in range(ps['num_speed_levels']):  # 0 slow first, to 2 fast if needed
        speeds_to = [l_to] * len(selected)
        max_arrival = float('-inf')
        fuel_ok = True
        for i, tk in enumerate(selected):
            end_t_k, fuel_u_k = compute_tug_stats(tk)
            from_n_k = sol.routes[tk][-1] if sol.routes[tk] else -1
            dist_to_k = get_distance(from_n_k, task_id)
            v_to_k = ps['speed_values'][l_to]
            arrival_k = end_t_k + (dist_to_k / v_to_k if v_to_k > 0 else 0.0)
            max_arrival = max(max_arrival, arrival_k)
            # Added fuel check
            rho_to_k = (v_to_k ** 2) / 1000.0
            fuel_to_k = ps['tugboat_beta'][tk] * ps['tugboat_horsepower'][tk] * dist_to_k * rho_to_k
            rho_serv = (v_serv ** 2) / 1000.0
            fuel_serv_k = ps['tugboat_alpha'][tk] * ps['tugboat_horsepower'][tk] * service_dist_s * rho_serv
            fuel_from_k = ps['tugboat_beta'][tk] * ps['tugboat_horsepower'][tk] * dist_from_s * rho_from_s
            total_added_k = fuel_to_k + fuel_serv_k + fuel_from_k
            if fuel_u_k + total_added_k > ps['tugboat_fuel_capacity'][tk]:
                fuel_ok = False
                break
        if not fuel_ok:
            continue
        # Time feasibility
        proposed_tau = max(tw_l, max_arrival)
        if proposed_tau <= tw_u and proposed_tau + service_t <= horizon:
            # Create and validate operator
            speeds_from = [0] * len(selected)  # slow from
            op = AppendTaskOperator(
                tugboat_ids=selected,
                task_id=task_id,
                start_time=proposed_tau,
                service_speed=service_speed,
                transit_speeds_to=speeds_to,
                transit_speeds_from=speeds_from
            )
            new_sol = op.run(sol)
            if validate(new_sol):
                return op, {}
            # If validation fails (rare, due to approx), try next speed

    # No feasible speed/operator found
    return None, {}