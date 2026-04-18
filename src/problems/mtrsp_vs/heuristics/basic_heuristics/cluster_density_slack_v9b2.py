from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def cluster_density_slack_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Cluster-Density & HP-Efficiency Insertion Strategy:
    1. Calculates 'Task Density': Tasks near other unsolved tasks in both space and time are prioritized.
    2. HP-Efficiency: Prefers tugboats that meet HP requirements with minimum 'overkill' to save large tugs.
    3. Multi-Segment Lookahead: Evaluates the impact of transit speed on the tugboat's next available time.
    """
    ps = problem_state
    sol = ps['current_solution']
    num_tasks = ps['num_tasks']
    num_tugs = ps['num_tugboats']
    speed_vals = ps['speed_values']
    dist_mat = ps['distance_matrix']
    validate = ps['validation_solution']
    
    unsolved = [t for t in range(1, num_tasks + 1) if t not in sol.task_tugboats]
    if not unsolved:
        return None, {}

    def get_dist(i: int, j: int) -> float:
        if i <= 0: key = f"0_{j}"
        elif j > num_tasks: key = f"{i}_{num_tasks + 1}"
        else: key = f"{i}_{j}"
        return dist_mat.get(key, 1e6)

    # 1. Calculate Task Density (Spatial-Temporal Hubs)
    task_scores = {}
    for t_id in unsolved:
        density = 0
        t_start_avg = (ps['task_time_window_lower'][t_id-1] + ps['task_time_window_upper'][t_id-1]) / 2
        for other_id in unsolved:
            if t_id == other_id: continue
            dist = get_dist(t_id, other_id)
            other_start_avg = (ps['task_time_window_lower'][other_id-1] + ps['task_time_window_upper'][other_id-1]) / 2
            time_diff = abs(t_start_avg - other_start_avg)
            # Higher score for tasks close to many others in space and time
            density += 1.0 / (1.0 + dist + time_diff)
        
        # Combine density with urgency (earliest deadline)
        urgency = 1.0 / (ps['task_time_window_upper'][t_id-1] + 1.0)
        task_scores[t_id] = density * 0.6 + urgency * 0.4

    sorted_tasks = sorted(unsolved, key=lambda x: task_scores[x], reverse=True)

    # 2. Evaluate Potential Insertions
    for t_id in sorted_tasks[:8]:  # Focus on top 8 dense/urgent candidates
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        
        # Find feasible tugboats and their "readiness"
        tug_options = []
        for k in range(num_tugs):
            route = sol.routes[k]
            last_node = route[-1] if route else 0
            ready_t = 0.0
            if route:
                prev_t = route[-1]
                ready_t = sol.task_start_times[prev_t] + (ps['task_service_distance'][prev_t-1] / speed_vals[sol.task_service_speeds[prev_t]])
            
            d_to = get_dist(last_node, t_id)
            # Try all speeds to find earliest arrival
            earliest_arr = ready_t + (d_to / speed_vals[2])
            
            if earliest_arr <= ps['task_time_window_upper'][t_id-1]:
                tug_options.append({
                    'k': k,
                    'ready_t': ready_t,
                    'last_node': last_node,
                    'dist_to': d_to,
                    'hp': ps['tugboat_horsepower'][k],
                    'pos': len(route)
                })

        # Sort tugs by HP efficiency (prefer smaller tugs that fit or high HP if needed)
        # and then by arrival time
        tug_options.sort(key=lambda x: (x['hp'], x['ready_t']))

        # 3. Form a Team (Greedy HP matching)
        potential_teams = []
        # Try single tug first
        for opt in tug_options:
            if opt['hp'] >= min_hp:
                potential_teams.append([opt])
        
        # Try pairs if allowed
        if max_tugs_allowed >= 2:
            for i in range(len(tug_options)):
                for j in range(i + 1, len(tug_options)):
                    if tug_options[i]['hp'] + tug_options[j]['hp'] >= min_hp:
                        potential_teams.append([tug_options[i], tug_options[j]])
                        if len(potential_teams) > 15: break # Cap search

        # 4. Evaluate Teams with Speed Optimization
        best_team_op = None
        best_team_score = float('inf')

        for team in potential_teams:
            # Synchronize team arrival
            # Try Slow and Medium service speeds (Fast is usually too fuel-intensive)
            for l_serv in [0, 1]:
                for l_to in [1, 2, 0]: # Try Medium, then Fast, then Slow transit
                    max_arr = 0.0
                    for member in team:
                        arr = member['ready_t'] + (member['dist_to'] / speed_vals[l_to])
                        max_arr = max(max_arr, arr)
                    
                    start_t = max(max_arr, ps['task_time_window_lower'][t_id-1])
                    if start_t > ps['task_time_window_upper'][t_id-1]:
                        continue
                        
                    duration = ps['task_service_distance'][t_id-1] / speed_vals[l_serv]
                    if start_t + duration > ps['planning_horizon']:
                        continue

                    # Calculate Approximate Fuel for this decision
                    fuel_cost = 0
                    for member in team:
                        k = member['k']
                        f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * member['dist_to'] * (speed_vals[l_to]**2 / 1000.0)
                        f_serv = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * ps['task_service_distance'][t_id-1] * (speed_vals[l_serv]**2 / 1000.0)
                        fuel_cost += (f_to + f_serv)

                    # Score: Fuel + Penalty for using too much HP + Penalty for late start
                    hp_sum = sum(m['hp'] for m in team)
                    hp_waste = hp_sum - min_hp
                    score = fuel_cost + (hp_waste * 0.1) + (start_t * 5.0)

                    if score < best_team_score:
                        op = InsertTaskOperator(
                            tugboat_ids=[m['k'] for m in team],
                            task_id=t_id,
                            positions=[m['pos'] for m in team],
                            start_time=start_t,
                            service_speed=l_serv,
                            transit_speeds_to=[l_to] * len(team),
                            transit_speeds_from=[1] * len(team)
                        )
                        if validate(op.run(sol)):
                            best_team_score = score
                            best_team_op = op
            
            if best_team_op: # Found a valid configuration for this team
                return best_team_op, {}

    return None, {}