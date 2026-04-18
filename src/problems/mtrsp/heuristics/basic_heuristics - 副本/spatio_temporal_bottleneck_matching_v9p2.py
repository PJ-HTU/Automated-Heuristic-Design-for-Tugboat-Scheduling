from src.problems.mtrsp.components import *
import math

def spatio_temporal_bottleneck_matching_v9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck Matching Heuristic.
    
    Strategy:
    1. Identifies tasks with high 'bottleneck' scores (high HP requirement + narrow TW).
    2. Calculates Spatio-Temporal Opportunity Cost (STOC) for tugboats.
    3. Uses a 'Tight-Fit' horsepower assignment to preserve heavy-duty assets.
    4. Balances fuel efficiency with the 'cost of future unavailability'.
    """
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Extract Parameters
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # State tracking
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Calculate current tugboat end states
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        f_used = 0.0
        c_time = 0.0
        c_loc = 0 # Depot
        if route:
            for tid in route:
                # Travel to task
                travel_time = time_matrix.get(f"{c_loc}_{tid}", 0.0)
                f_used += tugboat_beta[k] * tugboat_hp[k] * travel_time
                # Service
                st = current_solution.task_start_times[tid]
                f_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[tid-1]
                c_time = st + task_service_time[tid-1]
                c_loc = tid
        tugboat_states.append({'time': c_time, 'loc': c_loc, 'fuel': f_used})

    # 1. Calculate Global Bottleneck Metrics
    # A task is a bottleneck if its HP req is high relative to available HP in its time window
    task_bottleneck_score = {}
    for tid in unassigned_tasks:
        idx = tid - 1
        tw_center = (task_tw_lower[idx] + task_tw_upper[idx]) / 2
        # Density: how many other tasks overlap this one's window
        overlap_count = sum(1 for other in unassigned_tasks if 
                            max(task_tw_lower[idx], task_tw_lower[other-1]) <= 
                            min(task_tw_upper[idx], task_tw_upper[other-1]))
        
        hp_ratio = task_min_hp[idx] / (sum(tugboat_hp) / num_tugboats)
        window_tightness = 1.0 / (task_tw_upper[idx] - task_tw_lower[idx] + 0.5)
        task_bottleneck_score[tid] = hp_ratio * window_tightness * (1 + 0.1 * overlap_count)

    # 2. Evaluate Candidate Assignments
    candidates = []
    for tid in unassigned_tasks:
        idx = tid - 1
        req_hp = task_min_hp[idx]
        
        # Find all feasible tugboats for this task
        viable_tugs = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            travel_in = time_matrix.get(f"{state['loc']}_{tid}", 0.0)
            travel_out = time_matrix.get(f"{tid}_{num_tasks+1}", 0.0)
            
            arr_time = state['time'] + travel_in
            start_time = max(arr_time, task_tw_lower[idx])
            
            if start_time <= task_tw_upper[idx] and (start_time + task_service_time[idx]) <= planning_horizon:
                s_fuel = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[idx]
                t_fuel = tugboat_beta[k] * tugboat_hp[k] * (travel_in + travel_out)
                
                if state['fuel'] + s_fuel + t_fuel <= tugboat_fuel_cap[k]:
                    # Efficiency: HP matching + fuel
                    # Opportunity Cost: How much 'time' we consume from the tugboat's remaining life
                    opp_cost = (task_service_time[idx] + travel_in) / (planning_horizon - state['time'] + 0.01)
                    
                    viable_tugs.append({
                        'id': k,
                        'hp': tugboat_hp[k],
                        'start': start_time,
                        'fuel': s_fuel + t_fuel,
                        'opp_cost': opp_cost
                    })
        
        if not viable_tugs:
            continue

        # Sort tugboats by "Tight Fit" (smallest HP that is still useful)
        # This prevents using a 5000HP tug for a 1000HP task if a 1200HP tug is available
        viable_tugs.sort(key=lambda x: x['hp'])
        
        # Greedy combination for the task
        selected_tugs = []
        current_hp = 0.0
        max_start = 0.0
        sum_fuel = 0.0
        sum_opp = 0.0
        
        for vt in viable_tugs:
            if len(selected_tugs) >= task_max_tugs[idx]:
                break
            selected_tugs.append(vt['id'])
            current_hp += vt['hp']
            max_start = max(max_start, vt['start'])
            sum_fuel += vt['fuel']
            sum_opp += vt['opp_cost']
            
            if current_hp >= req_hp:
                # Valid combination found
                # Score = Bottleneck_Importance / (Fuel + Opportunity_Cost + HP_Waste)
                hp_waste = (current_hp - req_hp) / (req_hp + 1.0)
                final_score = task_bottleneck_score[tid] / (sum_fuel * 0.001 + sum_opp * 10 + hp_waste * 5 + 1.0)
                
                candidates.append({
                    'task_id': tid,
                    'tugs': list(selected_tugs),
                    'start_time': max_start,
                    'score': final_score
                })
                break

    if not candidates:
        return None, algorithm_data

    # 3. Selection: Highest Spatio-Temporal Utility
    candidates.sort(key=lambda x: x['score'], reverse=True)
    best = candidates[0]
    
    # 4. Operator Construction
    # Check if we can use Append (standard for end-of-route construction)
    # Since we calculated based on current tugboat end states, Append is safe.
    operator = AppendTaskOperator(
        tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    )
    
    # Update algorithm data for potential future learning
    if 'total_scheduled' not in algorithm_data:
        algorithm_data['total_scheduled'] = 0
    algorithm_data['total_scheduled'] += 1

    return operator, algorithm_data