from src.problems.mtrsp_vs.components import *
from typing import Dict, Any, Optional, List, Tuple, Union

def spatial_temporal_sync_f8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[InsertTaskOperator], dict]:
    """
    Spatial-Temporal Synchronization Heuristic:
    1. Identifies bottleneck tasks based on HP-demand vs. local tugboat availability.
    2. Uses a 'Minimum Synchronization Gap' logic to find tugboat teams that arrive 
       at similar times, reducing idle waiting and fuel-intensive 'fast' transits.
    3. Evaluates insertions across all possible route positions, not just appends.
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

    def get_ready_time(tug_id: int, pos: int, route: List[int]) -> float:
        if pos == 0: return 0.0
        prev_task = route[pos-1]
        start_t = sol.task_start_times[prev_task]
        v_s = speed_vals[sol.task_service_speeds[prev_task]]
        d_s = ps['task_service_distance'][prev_task-1]
        return start_t + (d_s / v_s)

    # Calculate task priorities based on "Resource Tightness"
    # Tasks requiring high HP relative to nearby tugboats are prioritized
    task_priorities = []
    avg_hp = sum(ps['tugboat_horsepower']) / num_tugs
    
    for t_id in unsolved:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        tw_l = ps['task_time_window_lower'][t_id - 1]
        tw_u = ps['task_time_window_upper'][t_id - 1]
        tw_width = max(tw_u - tw_l, 0.5)
        
        # Count how many tugboats can reach this task within the TW at medium speed
        reachable_count = 0
        for k in range(num_tugs):
            # Check availability from depot as a proxy for reachability
            if (get_dist(0, t_id) / speed_vals[1]) <= tw_u:
                reachable_count += 1
        
        hp_severity = min_hp / (avg_hp + 1e-6)
        tightness = (hp_severity * ps['planning_horizon']) / (tw_width * (reachable_count + 1))
        task_priorities.append((tightness, t_id))

    # Sort by tightness descending
    task_priorities.sort(key=lambda x: x[0], reverse=True)

    for _, t_id in task_priorities:
        min_hp = ps['task_min_horsepower'][t_id - 1]
        max_tugs_allowed = ps['task_max_tugs'][t_id - 1]
        
        # For this task, find the best insertion point for every tugboat
        tug_options = []
        for k in range(num_tugs):
            best_k_score = float('inf')
            best_k_config = None
            route = sol.routes[k]
            
            for p in range(len(route) + 1):
                from_node = route[p-1] if p > 0 else 0
                to_node = route[p] if p < len(route) else num_tasks + 1
                
                ready_t = get_ready_time(k, p, route)
                d_to = get_dist(from_node, t_id)
                d_serv = ps['task_service_distance'][t_id - 1]
                d_from = get_dist(t_id, to_node)
                
                # Evaluate speed levels
                for l_to in range(3):
                    arr_t = ready_t + (d_to / speed_vals[l_to])
                    if arr_t > ps['task_time_window_upper'][t_id - 1]: continue
                    
                    # Fuel cost for this tug's segment
                    f_to = ps['tugboat_beta'][k] * ps['tugboat_horsepower'][k] * d_to * (speed_vals[l_to]**2 / 1000.0)
                    f_serv_base = ps['tugboat_alpha'][k] * ps['tugboat_horsepower'][k] * d_serv / 1000.0
                    
                    # Estimate impact on existing route (if inserting in middle)
                    time_shift_cost = 0
                    if to_node <= num_tasks:
                        next_start = sol.task_start_times[to_node]
                        # Must be able to reach next task by its fixed start time
                        if arr_t + (d_serv / speed_vals[0]) + (d_from / speed_vals[2]) > next_start:
                            continue
                    
                    score = f_to + (arr_t * 2.0) # Bias towards earlier arrivals
                    if score < best_k_score:
                        best_k_score = score
                        best_k_config = {
                            'k': k, 'pos': p, 'arr_t': arr_t, 'f_to': f_to, 
                            'f_serv_base': f_serv_base, 'd_from': d_from, 'to_node': to_node
                        }
            
            if best_k_config:
                tug_options.append(best_k_config)

        # Try to form a team of 1 to max_tugs_allowed
        tug_options.sort(key=lambda x: x['arr_t'])
        
        # Greedy team selection: pick tugboats that minimize the max arrival time (sync point)
        for team_size in range(1, max_tugs_allowed + 1):
            if team_size > len(tug_options): break
            
            # Simple heuristic: try the 'team_size' tugboats that can arrive earliest
            team = tug_options[:team_size]
            total_hp = sum(ps['tugboat_horsepower'][c['k']] for c in team)
            
            if total_hp >= min_hp:
                # Synchronized start time
                sync_start = max(max(c['arr_t'] for c in team), ps['task_time_window_lower'][t_id-1])
                
                # Check if sync start is feasible for all
                if sync_start > ps['task_time_window_upper'][t_id-1]: continue
                
                # Determine service speed (prefer slow/medium for fuel)
                best_op = None
                min_op_fuel = float('inf')
                
                for l_serv in [0, 1, 2]:
                    serv_time = ps['task_service_distance'][t_id-1] / speed_vals[l_serv]
                    end_t = sync_start + serv_time
                    if end_t > ps['planning_horizon']: continue
                    
                    # Check return/transit feasibility for all team members
                    team_feasible = True
                    transit_speeds_from = []
                    for c in team:
                        if c['to_node'] <= num_tasks:
                            next_t = sol.task_start_times[c['to_node']]
                            found_lf = False
                            for lf in range(3):
                                if end_t + (c['d_from'] / speed_vals[lf]) <= next_t:
                                    transit_speeds_from.append(lf)
                                    found_lf = True
                                    break
                            if not found_lf:
                                team_feasible = False; break
                        else:
                            transit_speeds_from.append(0) # Back to depot, slow is fine
                    
                    if team_feasible:
                        op = InsertTaskOperator(
                            tugboat_ids=[c['k'] for c in team],
                            task_id=t_id,
                            positions=[c['pos'] for c in team],
                            start_time=sync_start,
                            service_speed=l_serv,
                            transit_speeds_to=[next((l for l in range(3) if c['arr_t'] <= sync_start), 1) for c in team],
                            transit_speeds_from=transit_speeds_from
                        )
                        
                        # Use a fuel-based cost to pick the best service speed
                        current_f = sum(c['f_serv_base'] * (speed_vals[l_serv]**2) for c in team)
                        if current_f < min_op_fuel:
                            if validate(op.run(sol)):
                                min_op_fuel = current_f
                                best_op = op
                
                if best_op:
                    return best_op, {}

    return None, {}