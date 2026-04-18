import random

def robust_bottleneck_greedy_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that prioritizes feasibility through full-path simulation.
    Ensures constraints on fuel, base capacity, time windows, and planning horizon are met.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_capacity = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Priority Scoring: Tightest Time Window + High HP
    # We use a normalized score to balance TW urgency and HP requirements
    def get_task_priority(t_idx):
        idx = t_idx - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_req = task_min_hp[idx]
        return tw_width - (hp_req * 0.05)

    uncompleted_tasks.sort(key=get_task_priority)

    # Pre-calculate current base usage to respect base_capacity (C7)
    base_usage = {} # Base index (negative) -> count
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b_id = tugboat_base_map[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 4. Attempt to insert tasks
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            b_id = tugboat_base_map[k]
            
            # --- FEASIBILITY CHECK: Base Capacity (C7) ---
            # If boat not used yet, check if base can dispatch another
            if not route:
                if base_usage.get(b_id, 0) >= base_caps[abs(b_id) - 1]:
                    continue
            
            # --- FEASIBILITY CHECK: Cumulative Fuel and Time Propagation ---
            # Calculate current state of tugboat k
            curr_time = 0.0
            curr_fuel = 0.0
            curr_node = str(b_id)
            
            # Re-simulate existing route to get accurate cumulative fuel/time
            valid_existing = True
            for r_task in route:
                r_idx = r_task - 1
                # Travel to task
                leg_time = time_matrix.get(f"{curr_node}_{r_task}", 999.0)
                curr_time = max(task_tw_lower[r_idx], curr_time + leg_time)
                curr_fuel += (beta[k] * tugboat_hp[k] * leg_time)
                # Service task
                curr_fuel += (alpha[k] * tugboat_hp[k] * task_service_time[r_idx])
                curr_time += task_service_time[r_idx]
                curr_node = str(r_task)
            
            # Evaluate adding the new task_id
            travel_time = time_matrix.get(f"{curr_node}_{task_id}", 999.0)
            arrival_time = curr_time + travel_time
            
            # (C10) Time window check
            if arrival_time > task_tw_upper[t_idx]:
                continue
            
            potential_start = max(task_tw_lower[t_idx], arrival_time)
            
            # (C11) Planning Horizon check
            if potential_start + task_service_time[t_idx] > horizon:
                continue
                
            # Fuel for this new task leg
            new_leg_fuel = (beta[k] * tugboat_hp[k] * travel_time) + \
                           (alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            
            # Return to base fuel (C14)
            dest_node = str(num_tasks + abs(b_id))
            return_time = time_matrix.get(f"{task_id}_{dest_node}", 999.0)
            return_fuel = beta[k] * tugboat_hp[k] * return_time
            
            if curr_fuel + new_leg_fuel + return_fuel <= fuel_capacity[k]:
                # Check if return time also fits horizon
                if potential_start + task_service_time[t_idx] + return_time <= horizon:
                    candidates.append({
                        'id': k,
                        'start': potential_start,
                        'hp': tugboat_hp[k]
                    })
        
        if not candidates:
            continue
            
        # 5. Form Collaborative Group
        # Sort by start time (efficiency) then by HP (to meet requirement faster)
        candidates.sort(key=lambda x: (x['start'], -x['hp']))
        
        selected_tugs = []
        total_hp = 0.0
        final_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            total_hp += cand['hp']
            final_start = max(final_start, cand['start'])
            
            if total_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Final sync check: Can the earliest tugs still start at final_start?
                    # (Since final_start is the max of the group's earliest arrivals)
                    if final_start <= task_tw_upper[t_idx]:
                        from .operators import AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=final_start
                        ), algorithm_data
                break # Requirement met but group too large or timing failed

    return None, algorithm_data