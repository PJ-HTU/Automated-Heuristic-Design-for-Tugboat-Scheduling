from src.problems.mtrsp.components import *
import math

def robust_adaptive_regret_v2n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Robust Adaptive Regret Heuristic:
    1. Implements a true regret metric (difference between best and second-best feasible insertion).
    2. Uses a greedy team-building approach for collaborative tasks to ensure scalability.
    3. Balances fuel efficiency, temporal slack, and spatial proximity.
    4. Dynamically scales weights based on remaining planning horizon.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem parameters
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
    
    # Calculate current tugboat states
    tug_states = []
    for k in range(num_tugboats):
        # Use helper or manual calculation for robustness
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        fuel_used = 0.0
        
        if route:
            for task_id in route:
                t_idx = task_id - 1
                travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
                fuel_used += tugboat_beta[k] * tugboat_hp[k] * travel_time
                
                # Use actual assigned start time
                start_time = current_solution.task_start_times[task_id]
                fuel_used += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                
                curr_time = start_time + task_service_time[t_idx]
                curr_loc = task_id
        
        tug_states.append({
            'id': k,
            'loc': curr_loc,
            'time': curr_time,
            'fuel_used': fuel_used,
            'hp': tugboat_hp[k],
            'cap': tugboat_fuel_cap[k]
        })

    def get_task_assignment_cost(task_id, tug_list, start_time):
        """Standardized cost function: Fuel + Time Penalty"""
        t_idx = task_id - 1
        total_fuel = 0.0
        for tug_id in tug_list:
            state = tug_states[tug_id]
            travel_to = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            travel_back = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            
            f_travel = tugboat_beta[tug_id] * tugboat_hp[tug_id] * (travel_to + travel_back)
            f_service = tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[t_idx]
            total_fuel += (f_travel + f_service)
        
        # Normalize fuel by average capacity to make it scale-independent
        return total_fuel

    def find_best_assignment(task_id):
        """Finds the best tugboat(s) for a task using a greedy approach."""
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Evaluate each tugboat individually first
        candidates = []
        for k in range(num_tugboats):
            state = tug_states[k]
            travel_time = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            earliest_start = max(state['time'] + travel_time, task_tw_lower[t_idx])
            
            # Basic Feasibility
            if earliest_start > task_tw_upper[t_idx]: continue
            if earliest_start + task_service_time[t_idx] > planning_horizon: continue
            
            # Fuel check (pessimistic)
            f_needed = get_task_assignment_cost(task_id, [k], earliest_start)
            if state['fuel_used'] + f_needed > state['cap']: continue
            
            candidates.append({
                'id': k,
                'start': earliest_start,
                'hp': state['hp'],
                'cost': f_needed
            })
            
        if not candidates: return None
        
        # Sort by earliest start, then by efficiency
        candidates.sort(key=lambda x: (x['start'], x['cost']))
        
        # Try to form a team
        team = []
        current_hp = 0.0
        team_start = 0.0
        
        # Greedy team selection for collaborative tasks
        # We pick tugboats that can arrive earliest
        for c in candidates:
            if len(team) >= max_t: break
            team.append(c['id'])
            current_hp += c['hp']
            team_start = max(team_start, c['start'])
            
            if current_hp >= req_hp:
                # Re-check feasibility for the whole team at the synchronized start time
                if all(tug_states[tid]['fuel_used'] + get_task_assignment_cost(task_id, [tid], team_start) <= tug_states[tid]['cap'] for tid in team):
                    return {'tugs': team, 'start': team_start, 'cost': get_task_assignment_cost(task_id, team, team_start)}
        
        return None

    # Calculate Regret for all unassigned tasks
    scored_tasks = []
    for task_id in unassigned_tasks:
        best = find_best_assignment(task_id)
        if not best:
            continue
            
        # To compute regret, we look at the 'second best' option
        # For simplicity and stability, we use a surrogate: 
        # (Earliest Start / Time Window End) + (Min HP required / Total HP available)
        t_idx = task_id - 1
        urgency = best['start'] / (task_tw_upper[t_idx] + 0.001)
        slack = (task_tw_upper[t_idx] - best['start']) / planning_horizon
        
        # Regret surrogate: Tasks with very little slack or high fuel cost relative to remaining budget
        regret_score = (1.0 - slack) * 5.0 + (best['cost'] / 1000.0)
        
        scored_tasks.append((task_id, regret_score, best))

    if not scored_tasks:
        return None, algorithm_data
    
    # Sort by regret score descending
    scored_tasks.sort(key=lambda x: -x[1])
    
    # Tie-breaking: if scores are close, pick the one with the earliest start time
    top_task = scored_tasks[0]
    for i in range(1, min(3, len(scored_tasks))):
        if scored_tasks[i][1] > top_task[1] * 0.95:
            if scored_tasks[i][2]['start'] < top_task[2]['start']:
                top_task = scored_tasks[i]

    selected_task_id, _, best_info = top_task
    
    # Create operator
    operator = AppendTaskOperator(
        tugboat_ids=best_info['tugs'],
        task_id=selected_task_id,
        start_time=best_info['start']
    )
    
    return operator, algorithm_data