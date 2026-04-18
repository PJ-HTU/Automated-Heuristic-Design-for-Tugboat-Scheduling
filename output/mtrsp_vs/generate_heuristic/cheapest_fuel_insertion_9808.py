from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional
import heapq
def cheapest_fuel_insertion_9808(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    CheapestFuelInsertion heuristic: Constructive insertion heuristic that prioritizes adding the unassigned task with the lowest estimated minimum fuel insertion cost.
    Maintains a priority (via sorting top candidates) of unassigned tasks based on approximate minimum fuel cost for single-tug append from depot using slow speed.
    For top candidate tasks (single-tug feasible by HP), exhaustively tries feasible insertion positions in the last max_insert_depth positions of each eligible tugboat's route.
    For each position, selects the lowest feasible transit-to speed (l_to) that satisfies the task's time window for service start, and lowest service speed (l_s) that fits within planning horizon.
    Uses slowest from speed (l_from=0). Simulates the InsertTaskOperator application, validates the new solution fully (TW, HP, fuel capacity, time propagation, etc.), and selects the operator yielding the lowest new total_cost (equivalent to minimizing added fuel since penalty reduction is fixed at -W per added task).
    If no single-tug insertion feasible, falls back to multi-tug append-only for tasks requiring multi-tug (min_hp > max single HP), using greedy strongest tugs combo, trying all speed levels (same for all tugs).
    Prioritizes insertions into existing routes (including append at end); new routes handled naturally as pos=0 on empty routes.
    Returns the best valid InsertTaskOperator or None if no feasible insertion found.
    Does not modify problem_state or algorithm_data; returns empty dict if no updates needed.

    Hyper-parameters in kwargs (all with defaults):
        - max_tasks_to_try (int, default=15): Number of top estimated cheapest tasks to fully evaluate for single-tug insertions.
        - max_insert_depth (int, default=5): Number of recent positions to try per route (last N + end position).
        - enable_multi_tug_fallback (bool, default=True): Whether to attempt multi-tug for high-HP tasks if no single-tug feasible.

    Returns:
        InsertTaskOperator or None: The best operator to insert the cheapest-fuel task feasibly.
        dict: Empty dict (no persistent algorithm data needed).
    """
    ps = problem_state
    current_sol = ps['current_solution']
    validate_sol = ps['validation_solution']
    get_ps = ps['get_problem_state']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    tw_lower = ps['task_time_window_lower']
    tw_upper = ps['task_time_window_upper']
    task_d_serv = ps['task_service_distance']
    tug_hp = ps['tugboat_horsepower']
    tug_alpha = ps['tugboat_alpha']
    tug_beta = ps['tugboat_beta']
    planning_h = ps['planning_horizon']

    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved_tasks:
        return None, {}

    max_hp_single = max(tug_hp) if tug_hp else 0.0

    # Helper functions
    def get_distance(i: int, j: int) -> float:
        nt = num_tasks
        if i == 0:
            key = f'0_{j}'
        elif j == nt + 1:
            key = f'{i}_{nt + 1}'
        else:
            key = f'{i}_{j}'
        return ps['distance_matrix'].get(key, float('inf'))

    def ready_time_at_exit(k: int, from_node: int, sol: 'Solution') -> float:
        if from_node <= 0:
            return 0.0
        start_t = sol.task_start_times[from_node]
        l_s = sol.task_service_speeds[from_node]
        d_s = task_d_serv[from_node - 1]
        v_s = speed_vals[l_s]
        return start_t + (d_s / v_s if v_s > 0 else float('inf'))

    def fuel_transit_est(k: int, dist: float, l: int) -> float:
        if dist <= 0:
            return 0.0
        v = speed_vals[l]
        return tug_beta[k] * tug_hp[k] * dist * (v ** 2 / 1000.0)

    def fuel_service_est(k: int, d_s: float, l: int) -> float:
        v = speed_vals[l]
        return tug_alpha[k] * tug_hp[k] * d_s * (v ** 2 / 1000.0)

    # Estimate min fuel cost for priority (depot approx)
    task_est = {}
    for task_id in unsolved_tasks:
        min_est = float('inf')
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        d_to = get_distance(0, task_id)
        d_from = get_distance(task_id, num_tasks + 1)
        d_s = task_d_serv[task_id - 1]
        for k in range(num_tugs):
            if tug_hp[k] >= min_hp_req:
                est = (fuel_transit_est(k, d_to, 0) + fuel_service_est(k, d_s, 0) +
                       fuel_transit_est(k, d_from, 0))
                min_est = min(min_est, est)
        task_est[task_id] = min_est if min_est < float('inf') else float('inf')

    # Sort unsolved by est min fuel (priority queue sim via top slice)
    priority_tasks = sorted(unsolved_tasks, key=lambda t: task_est[t])
    max_tasks_try = kwargs.get('max_tasks_to_try', 15)
    max_insert_d = kwargs.get('max_insert_depth', 5)

    best_op: Optional[InsertTaskOperator] = None
    best_new_cost = float('inf')
    trials = 0

    # Phase 1: Single-tug insertions for priority tasks (HP-feasible)
    for task_id in priority_tasks[:max_tasks_try]:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        if min_hp_req > max_hp_single:
            continue  # defer to multi
        t_lower = tw_lower[task_id - 1]
        t_upper = tw_upper[task_id - 1]
        d_s_task = task_d_serv[task_id - 1]
        route_k_all = current_sol.routes
        for k in range(num_tugs):
            if tug_hp[k] < min_hp_req:
                continue
            route_k = route_k_all[k]
            rlen = len(route_k)
            pos_start = max(0, rlen - max_insert_d + 1)
            for pos in range(pos_start, rlen + 1):
                from_node = -1 if pos == 0 else route_k[pos - 1]
                ready_exit_t = ready_time_at_exit(k, from_node, current_sol)
                dist_to = get_distance(0 if from_node == -1 else from_node, task_id)
                # Prefer lowest l_to feasible for TW
                l_to_best = -1
                proposed_start_best = float('inf')
                for l_to_cand in range(3):
                    v_to = speed_vals[l_to_cand]
                    tt_to = dist_to / v_to if v_to > 0 else float('inf')
                    arr_entrance = ready_exit_t + tt_to
                    prop_start = max(arr_entrance, t_lower)
                    if prop_start <= t_upper:
                        l_to_best = l_to_cand
                        proposed_start_best = prop_start
                        break  # lowest first
                if l_to_best == -1:
                    continue
                # Lowest l_s feasible for horizon
                l_s_best = -1
                for l_s_cand in range(3):
                    v_s = speed_vals[l_s_cand]
                    tt_s = d_s_task / v_s if v_s > 0 else float('inf')
                    if proposed_start_best + tt_s <= planning_h:
                        l_s_best = l_s_cand
                        break
                if l_s_best == -1:
                    continue
                l_from_best = 0  # lowest fuel
                # Create and test operator
                op = InsertTaskOperator(
                    tugboat_ids=k,
                    task_id=task_id,
                    positions=pos,
                    start_time=proposed_start_best,
                    service_speed=l_s_best,
                    transit_speeds_to=l_to_best,
                    transit_speeds_from=l_from_best
                )
                new_sol = op.run(current_sol)
                trials += 1
                if validate_sol(new_sol):
                    new_ps_d = get_ps(new_sol)
                    new_c = new_ps_d['total_cost']
                    if new_c < best_new_cost:
                        best_new_cost = new_c
                        best_op = op

    # Phase 2: Multi-tug fallback if no single found and enabled
    enable_multi = kwargs.get('enable_multi_tug_fallback', True)
    if best_op is None and enable_multi:
        def get_min_tug_combo(tid: int) -> Optional[list]:
            min_hpr = ps['task_min_horsepower'][tid - 1]
            maxt = ps['task_max_tugs'][tid - 1]
            tug_sorted = sorted(range(num_tugs), key=lambda kk: -tug_hp[kk])
            sel = []
            chp = 0.0
            for kk in tug_sorted:
                sel.append(kk)
                chp += tug_hp[kk]
                if chp >= min_hpr and len(sel) <= maxt:
                    return sorted(sel)
            return None

        multi_tasks = [t for t in unsolved_tasks if ps['task_min_horsepower'][t-1] > max_hp_single]
        pri_multi = sorted(multi_tasks, key=lambda t: task_est.get(t, float('inf')))
        for task_id in pri_multi:
            combo = get_min_tug_combo(task_id)
            if not combo:
                continue
            positions = [len(current_sol.routes[kk]) for kk in combo]
            t_lower = tw_lower[task_id - 1]
            t_upper = tw_upper[task_id - 1]
            d_s_task = task_d_serv[task_id - 1]
            # Try uniform speeds across tugs (append only)
            for l_to_u in range(3):
                for l_s_u in range(3):
                    for l_from_u in range(3):
                        # Max arrival
                        max_arr = 0.0
                        for kk in combo:
                            fnode = -1 if not current_sol.routes[kk] else current_sol.routes[kk][-1]
                            d_to_k = get_distance(0 if fnode == -1 else fnode, task_id)
                            v_to_u = speed_vals[l_to_u]
                            tt_to_k = d_to_k / v_to_u if v_to_u > 0 else float('inf')
                            rdy_k = ready_time_at_exit(kk, fnode, current_sol)
                            arr_k = rdy_k + tt_to_k
                            max_arr = max(max_arr, arr_k)
                        prop_start = max(max_arr, t_lower)
                        if prop_start > t_upper:
                            continue
                        v_s_u = speed_vals[l_s_u]
                        tt_s_u = d_s_task / v_s_u if v_s_u > 0 else float('inf')
                        if prop_start + tt_s_u > planning_h:
                            continue
                        op = InsertTaskOperator(
                            tugboat_ids=combo,
                            task_id=task_id,
                            positions=positions,
                            start_time=prop_start,
                            service_speed=l_s_u,
                            transit_speeds_to=[l_to_u] * len(combo),
                            transit_speeds_from=[l_from_u] * len(combo)
                        )
                        new_sol = op.run(current_sol)
                        trials += 1
                        if validate_sol(new_sol):
                            new_ps_d = get_ps(new_sol)
                            new_c = new_ps_d['total_cost']
                            if new_c < best_new_cost:
                                best_new_cost = new_c
                                best_op = op

    if best_op is None:
        return None, {}
    return best_op, {'trials': trials, 'inserted_task': best_op.task_id}