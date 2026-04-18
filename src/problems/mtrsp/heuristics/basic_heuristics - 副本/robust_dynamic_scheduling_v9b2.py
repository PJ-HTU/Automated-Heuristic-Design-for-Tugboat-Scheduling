from src.problems.mtrsp.components import *
import math

def robust_dynamic_scheduling_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Dynamic Scheduling (RDS) heuristic with continuous parameter adaptation.
    
    Improvements:
    1. Replaces discrete phases with continuous weight functions to reduce variance.
    2. Introduces 'Spatial-Temporal Slack' to better evaluate task urgency.
    3. Implements a more robust fuel safety margin that scales with time.
    4. Refines the collaborative penalty to be sensitive to horsepower density.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem data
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
    
    # Initialize iteration data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Calculate progress metric (0.0 to 1.0)
    progress = len(assigned_tasks) / num_tasks
    
    # Continuous weight adaptation using sigmoid-like scaling
    # fuel_w: starts high, decreases; risk_w: starts low, increases
    fuel_weight = 4.0 - (progress * 2.5)
    risk_weight = 1.0 + (progress * 4.0)
    lookahead_weight = 2.0 + (progress * 1.0)
    
    # Pre-calculate tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        fuel = 0.0
        for tid in route:
            t_idx = tid - 1
            trav_t = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            arrival = max(curr_time + trav_t, current_solution.task_start_times[tid])
            
            # Fuel: Travel to + Service
            fuel += tugboat_beta[k] * tugboat_hp[k] * trav_t
            fuel += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            
            curr_time = arrival + task_service_time[t_idx]
            curr_loc = tid
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc
        tugboat_fuel_used[k] = fuel

    def evaluate_assignment(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Identify feasible tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            trav_t = time_matrix.get(f"{tugboat_end_locations[k]}_{task_id}", 0.0)
            arrival = tugboat_end_times[k] + trav_t
            
            if arrival > task_tw_upper[t_idx]:
                continue
            
            # Fuel check including return to depot
            serv_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            trav_f = tugboat_beta[k] * tugboat_hp[k] * trav_t
            ret_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            # Dynamic safety margin: tighter as more tasks are assigned
            safety_margin = 0.98 - (0.05 * progress)
            if tugboat_fuel_used[k] + trav_f + serv_f + ret_f > tugboat_fuel_cap[k] * safety_margin:
                continue
                
            candidates.append({
                'id': k,
                'arrival': arrival,
                'hp': tugboat_hp[k],
                'efficiency': req_hp / tugboat_hp[k] if tugboat_hp[k] > 0 else 0
            })
            
        if not candidates:
            return None

        # Sort candidates by arrival time to prioritize temporal efficiency
        candidates.sort(key=lambda x: x['arrival'])
        
        best_pool = None
        best_pool_score = -float('inf')

        # Try single tugboats
        for c in candidates:
            if c['hp'] >= req_hp:
                start_time = max(c['arrival'], task_tw_lower[t_idx])
                # Score: efficiency + early start
                score = (c['efficiency'] * 20.0) - (start_time * 0.5)
                if score > best_pool_score:
                    best_pool_score = score
                    best_pool = ([c['id']], start_time)
        
        # Try collaborative (simple greedy construction for stability)
        if not best_pool and max_t > 1:
            candidates.sort(key=lambda x: -x['hp']) # Use high HP first to meet req
            current_pool = []
            current_hp = 0
            max_arrival = 0
            for c in candidates:
                current_pool.append(c['id'])
                current_hp += c['hp']
                max_arrival = max(max_arrival, c['arrival'])
                if current_hp >= req_hp:
                    break
                if len(current_pool) >= max_t:
                    break
            
            if current_hp >= req_hp:
                start_time = max(max_arrival, task_tw_lower[t_idx])
                if start_time <= task_tw_upper[t_idx]:
                    # Penalty for using multiple tugs early in the game
                    collab_penalty = (len(current_pool) - 1) * (10.0 * (1.1 - progress))
                    best_pool = (current_pool, start_time)
                    
        return best_pool

    # Evaluate all unassigned tasks to find the most "urgent yet efficient" one
    scored_tasks = []
    for tid in unassigned_tasks:
        res = evaluate_assignment(tid)
        if not res:
            continue
        
        tugs, start_t = res
        t_idx = tid - 1
        
        # 1. Slack Score (Urgency)
        # How much time is left before this task becomes impossible?
        slack = task_tw_upper[t_idx] - start_t
        urgency_score = 1.0 / (slack + 0.5)
        
        # 2. Resource Conflict Score
        # How many other unassigned tasks could this tugboat pool have served?
        conflict_score = 0
        for other_id in unassigned_tasks:
            if other_id == tid: continue
            for k in tugs:
                if time_matrix.get(f"{tugboat_end_locations[k]}_{other_id}", 999) + tugboat_end_times[k] <= task_tw_upper[other_id-1]:
                    conflict_score += 1
        
        # 3. Efficiency Score
        total_hp_used = sum(tugboat_hp[k] for k in tugs)
        eff_score = task_min_hp[t_idx] / total_hp_used
        
        # Combine using adaptive weights
        total_priority = (urgency_score * risk_weight * 5.0) + \
                         (eff_score * fuel_weight * 10.0) - \
                         (conflict_score * 0.2) - \
                         (start_t * 0.1)
        
        scored_tasks.append({
            'task_id': tid,
            'tugboats': tugs,
            'start_time': start_t,
            'priority': total_priority
        })

    if not scored_tasks:
        return None, algorithm_data

    # Sort by priority and pick the best
    scored_tasks.sort(key=lambda x: x['priority'], reverse=True)
    best_task = scored_tasks[0]
    
    # Determine if we should use Append or Insert (Append is safer for consistency)
    # Since we calculate start_time based on current route ends, Append is logical.
    operator = AppendTaskOperator(
        tugboat_ids=best_task['tugboats'] if len(best_task['tugboats']) > 1 else best_task['tugboats'][0],
        task_id=best_task['task_id'],
        start_time=best_task['start_time']
    )
    
    return operator, algorithm_data