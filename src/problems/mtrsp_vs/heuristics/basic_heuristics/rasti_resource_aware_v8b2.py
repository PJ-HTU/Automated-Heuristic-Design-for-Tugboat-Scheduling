from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def rasti_resource_aware_v8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Resource-Aware Spatio-Temporal Insertion (RASTI) Heuristic.
    Focuses on matching task horsepower bottlenecks with efficient tugboat routing.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

    def get_route_timing(tug_id: int):
        """Precompute finish times for each position in a tug's route."""
        route = sol.routes[tug_id]
        timings = [0.0] # Time at start (node 0)
        curr_time = 0.0
        for i, t_id in enumerate(route):
            start_t = sol.task_start_times[t_id]
            d_serv = ps['task_service_distance'][t_id - 1]
            v_serv = speed_vals[sol.task_service_speeds[t_id]]
            curr_time = start_t + (d_serv / v_serv)
            timings.append(curr_time)
        return timings

    # Precompute all tug timings
    tug_timings = [get_route_timing(k) for k in range(num_tugs)]

    best_overall_op = None
    min_overall_score = float('inf')

    # Sort tasks by a combination of HP demand and TW tightness
    prioritized_tasks = []
    for t_id in unsolved:
        tw_width = ps['task_time_window_upper'][t_id-1] - ps['task_time_window_lower'][t_id-1]
        hp_req = ps['task_min_horsepower'][t_id-1]
        # Bottleneck score: high HP and tight TW
        priority_score = hp_req / (tw_width + 0.5)
        prioritized_tasks.append((priority_score, t_id))
    
    prioritized_tasks.sort(key=lambda x: x[0], reverse=True)

    # Limit search to top bottleneck tasks to maintain performance
    for _, t_id in prioritized_tasks[:10]:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs = ps['task_max_tugs'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        d_serv = ps['task_service_distance'][t_id - 1]

        # Find best insertion for this task
        candidate_tugs = []
        for k in range(num_tugs):
            hp_k = ps['tugboat_horsepower'][k]
            route = sol.routes[k]
            for p in range(len(route) + 1):
                from_node = route[p-1] if p > 0 else 0
                to_node = route[p] if p < len(route) else num_tasks + 1
                
                ready_t = tug_timings[k][p]
                dist_to = get_dist(from_node, t_id)
                
                # Check if even at max speed we can make it
                if ready_t + (dist_to / speed_vals[2]) > tw_u:
                    continue
                
                # Heuristic cost for this tug: fuel coefficient * detour distance
                detour = dist_to + get_dist(t_id, to_node) - get_dist(from_node, to_node)
                cost = ps['tugboat_beta'][k] * hp_k * detour
                candidate_tugs.append({'k': k, 'p': p, 'cost': cost, 'ready_t': ready_t, 'from': from_node, 'to': to_node})

        candidate_tugs.sort(key=lambda x: x['cost'])

        # Try to form a team of tugboats starting from the cheapest
        for team_size in range(1, max_tugs + 1):
            if team_size > len(candidate_tugs): break
            
            # Simple greedy selection of the best tugs for this task
            team = candidate_tugs[:team_size]
            total_hp = sum(ps['tugboat_horsepower'][cand['k']] for cand in team)
            
            if total_hp >= min_hp:
                # Optimize configuration for this team
                # Try medium service speed first (index 1)
                l_serv = 1
                t_serv = d_serv / speed_vals[l_serv]
                
                # Determine earliest possible start time (synchronized)
                # Use slowest possible transit to save fuel
                best_start = -1
                transit_to_levels = []
                
                possible_team = True
                max_arrival = 0.0
                for member in team:
                    d_to = get_dist(member['from'], t_id)
                    # Find slowest feasible transit speed
                    found_l = -1
                    for l_to in [0, 1, 2]:
                        arr = member['ready_t'] + (d_to / speed_vals[l_to])
                        if arr <= tw_u:
                            found_l = l_to
                            max_arrival = max(max_arrival, arr)
                            break
                    if found_l == -1:
                        possible_team = False
                        break
                    transit_to_levels.append(found_l)
                
                if not possible_team: continue
                
                start_t = max(max_arrival, tw_l)
                end_t = start_t + t_serv
                
                if end_t > ps['planning_horizon']: continue
                
                # Check feasibility for all next tasks in routes
                transit_from_levels = []
                for member in team:
                    d_from = get_dist(t_id, member['to'])
                    found_lf = -1
                    if member['to'] <= num_tasks:
                        next_start = sol.task_start_times[member['to']]
                        for lf in [0, 1, 2]:
                            if end_t + (d_from / speed_vals[lf]) <= next_start:
                                found_lf = lf
                                break
                    else:
                        found_lf = 0 # Return to depot
                    
                    if found_lf == -1:
                        possible_team = False
                        break
                    transit_from_levels.append(found_lf)
                
                if possible_team:
                    # Score based on team cost and time efficiency
                    team_score = sum(c['cost'] for c in team) + (start_t * 10.0)
                    if team_score < min_overall_score:
                        op = InsertTaskOperator(
                            tugboat_ids=[c['k'] for c in team],
                            task_id=t_id,
                            positions=[c['p'] for c in team],
                            start_time=start_t,
                            service_speed=l_serv,
                            transit_speeds_to=transit_to_levels,
                            transit_speeds_from=transit_from_levels
                        )
                        try:
                            if validate(op.run(sol)):
                                min_overall_score = team_score
                                best_overall_op = op
                                # Early exit if we found a good insertion for a high priority task
                                return best_overall_op, {}
                        except:
                            continue
    
    return best_overall_op, {}