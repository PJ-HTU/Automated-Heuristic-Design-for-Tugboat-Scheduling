from src.problems.mtrsp_vs.components import *
def max_tasks_fast_greedy_e07d(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    MaxTasksFastGreedy heuristic: Aggressively adds the unsolved task with the tightest time window (smallest TW width)
    by appending it to the routes of the minimal number of preferred tugboats (idle first, then least-loaded routes).
    Uses fast speeds (default 2) for transit-to, service, and transit-from to enable fitting more tasks quickly.
    Sets task start time to the lower TW bound for urgency. Validates the new solution after applying the operator.
    Falls back to medium speeds (default 1) if fast is infeasible. Stops generating moves if frac_tasks_solved >= target_fraction_solved (default 0.8),
    signaling shift to fuel optimization phase.

    Required keys from problem_state:
        - current_solution (Solution): Current partial solution to extend.
        - frac_tasks_solved (float): Fraction of tasks solved; used to check termination.
        - num_tasks (int): Total tasks (1 to num_tasks).
        - num_tugboats (int): Total tugboats (0 to num_tugboats-1).
        - task_time_window_lower (list[float]): TW lower bounds (0-indexed).
        - task_time_window_upper (list[float]): TW upper bounds (0-indexed).
        - task_min_horsepower (list[float]): Min HP demand per task (0-indexed).
        - task_max_tugs (list[int]): Max tugs per task (0-indexed).
        - tugboat_horsepower (list[float]): HP per tugboat.
        - planning_horizon (float): Used implicitly in validation.
        - validation_solution (callable): To check if new_solution is feasible (all constraints C1-C13).

    algorithm_data (dict): Not used or modified by this heuristic.

    Hyper-parameters in kwargs (all optional with defaults):
        - target_fraction_solved (float, default=0.8): Stop adding tasks if frac_tasks_solved >= this.
        - speed_fast (int, default=2): Fast speed level for primary attempt.
        - speed_fallback (int, default=1): Medium speed level for fallback attempt.

    Returns:
        (AppendTaskOperator or None, dict): The operator to append the selected task with chosen tugs/speeds/start_time
        if a feasible move found after validation; else None. Updated algorithm_data is always {}.
        Returns None if frac_tasks_solved >= target_fraction_solved, no unsolved tasks, or no feasible tug assignment/speeds.
    """
    current_solution = problem_state['current_solution']
    frac_solved = problem_state.get('frac_tasks_solved', 0.0)
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    min_hp = problem_state['task_min_horsepower']
    max_tugs_list = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    validate_sol = problem_state['validation_solution']

    target_frac = kwargs.get('target_fraction_solved', 0.8)
    if frac_solved >= target_frac:
        return None, {}

    # Compute unsolved tasks (1-indexed)
    solved_tasks = set(current_solution.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved_tasks:
        return None, {}

    # Sort unsolved by TW width ascending (tightest first)
    tw_widths = [(t, tw_upper[t-1] - tw_lower[t-1]) for t in unsolved_tasks]
    tw_widths.sort(key=lambda x: x[1])
    target_task = tw_widths[0][0]

    # Compute current route lengths (load)
    route_lengths = [len(current_solution.routes[k]) for k in range(num_tugboats)]

    # Prefer idle tugs (load 0)
    idle_tugs = [k for k in range(num_tugboats) if route_lengths[k] == 0]
    active_tugs = [k for k in range(num_tugboats) if route_lengths[k] > 0]

    def select_minimal_tugs(candidates, task_min_hp, task_max_tugs):
        if not candidates:
            return None
        # Greedy: largest HP first to minimize count
        sorted_cand = sorted(candidates, key=lambda k: -tug_hp[k])
        selected = []
        total = 0.0
        for k in sorted_cand:
            selected.append(k)
            total += tug_hp[k]
            if total >= task_min_hp:
                break
            if len(selected) >= task_max_tugs:
                break
        if total >= task_min_hp and len(selected) <= task_max_tugs:
            return sorted(selected)  # sorted for consistency
        return None

    task_min_hp_req = min_hp[target_task - 1]
    task_max_tugs = max_tugs_list[target_task - 1]

    # Try idle first
    selected_tugs = select_minimal_tugs(idle_tugs, task_min_hp_req, task_max_tugs)
    if selected_tugs is None and active_tugs:
        # Fallback to least-loaded active tugs
        min_load = min(route_lengths[k] for k in active_tugs)
        low_load_tugs = [k for k in active_tugs if route_lengths[k] == min_load]
        selected_tugs = select_minimal_tugs(low_load_tugs, task_min_hp_req, task_max_tugs)

    if selected_tugs is None:
        return None, {}

    start_time = tw_lower[target_task - 1]
    num_selected = len(selected_tugs)
    speed_fast = kwargs.get('speed_fast', 2)
    speed_fallback = kwargs.get('speed_fallback', 1)

    # Try fast speeds first
    for speeds in [(speed_fast, 'fast'), (speed_fallback, 'fallback')]:
        service_speed = speeds[0]
        transit_to = [speeds[0]] * num_selected
        transit_from = [speeds[0]] * num_selected
        try:
            op = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=target_task,
                start_time=start_time,
                service_speed=service_speed,
                transit_speeds_to=transit_to,
                transit_speeds_from=transit_from
            )
            new_solution = op.run(current_solution)
            if validate_sol(new_solution):
                return op, {}
        except ValueError:
            # Operator init/run fails (e.g., conflict, invalid), skip this speed
            continue

    # No feasible speed found
    return None, {}