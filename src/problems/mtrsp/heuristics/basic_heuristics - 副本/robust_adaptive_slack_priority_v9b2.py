from src.problems.mtrsp.components import *
import random
import math

def robust_adaptive_slack_priority_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Robust Adaptive Slack Priority heuristic.
    
    Strategies:
    1. Continuous Weighting: Uses smooth transitions for strategy weights instead of discrete phases.
    2. Slack-Aware Urgency: Prioritizes tasks based on available temporal slack and resource scarcity.
    3. Restricted Candidate Selection: Introduces controlled randomness to avoid instance-specific traps.
    4. Dynamic Fuel Buffering: Adjusts fuel safety margins based on remaining horizon.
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
    
    # Initialize algorithm data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Calculate global state
    completion_rate = len(assigned_tasks) / num_tasks
    
    # Continuous weight adjustment (Sigmoid-style)
    # Early: Focus on fuel and lookahead. Late: Focus on risk and deadlines.
    fuel_weight = 4.0 * (1.0 - completion_rate) + 0.5
    risk_weight = 1.0 + 4.0 * completion_rate
    lookahead_weight = 2.5
    
    # Update tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_time = 0.0
        curr_loc = 0
        for tid in route:
            travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            arrival = max(curr_time + travel, current_solution.task_start_times[tid])
            duration = task_service_time[tid - 1]
            
            # Fuel calc
            f_travel = tugboat_beta[k] * tugboat_hp[k] * travel
            f_service = tugboat_alpha[k] * tugboat_hp[k] * duration
            tugboat_fuel_used[k] += (f_travel + f_service)
            
            curr_time = arrival + duration
            curr_loc = tid
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc

    def evaluate_task_tugboat_fit(task_id, tug_id):
        t_idx = task_id - 1
        curr_loc = tugboat_end_locations[tug_id]
        curr_time = tugboat_end_times[tug_id]
        
        travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
        arrival = curr_time + travel_time
        
        if arrival > task_tw_upper[t_idx]:
            return None
        
        start_time = max(arrival, task_tw_lower[t_idx])
        if start_time + task_service_time[t_idx] > planning_horizon:
            return None
            
        # Fuel check including return to depot
        ret_time = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
        fuel_req = (tugboat_beta[tug_id] * tugboat_hp[tug_id] * (travel_time + ret_time) +
                    tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[t_idx])
        
        # Dynamic safety margin: tighter as we near completion
        safety_margin = 0.98 - (0.05 * (1.0 - completion_rate))
        if tugboat_fuel_used[tug_id] + fuel_req > tugboat_fuel_cap[tug_id] * safety_margin:
            return None
            
        return {
            'id': tug_id,
            'arrival': arrival,
            'start': start_time,
            'fuel_cost': fuel_req,
            'hp': tugboat_hp[tug_id]
        }

    task_candidates = []
    for tid in unassigned_tasks:
        t_idx = tid - 1
        
        # Identify all feasible tugboats for this task
        viable = []
        for k in range(num_tugboats):
            fit = evaluate_task_tugboat_fit(tid, k)
            if fit:
                viable.append(fit)
        
        if not viable:
            continue
            
        # Try to find the best combination (Greedy HP matching)
        viable.sort(key=lambda x: x['start']) # Prioritize earliest availability
        
        best_combo = None
        # Try single tugboat first
        for v in sorted(viable, key=lambda x: x['hp']):
            if v['hp'] >= task_min_hp[t_idx]:
                best_combo = ([v['id']], v['start'])
                break
        
        # Try collaborative if needed or if single failed
        if not best_combo and task_max_tugs[t_idx] > 1:
            viable_by_arrival = sorted(viable, key=lambda x: x['arrival'])
            for r in range(2, task_max_tugs[t_idx] + 1):
                if len(viable_by_arrival) < r: break
                # Take the r earliest arriving tugboats
                combo_subset = viable_by_arrival[:r]
                if sum(c['hp'] for c in combo_subset) >= task_min_hp[t_idx]:
                    start_t = max(max(c['arrival'] for c in combo_subset), task_tw_lower[t_idx])
                    if start_t <= task_tw_upper[t_idx]:
                        best_combo = ([c['id'] for c in combo_subset], start_t)
                        break
        
        if best_combo:
            t_ids, s_time = best_combo
            
            # SCORING LOGIC
            # 1. Slack: How much delay is possible? (Lower slack = higher priority)
            slack = task_tw_upper[t_idx] - s_time
            slack_score = 10.0 / (slack + 0.5)
            
            # 2. Resource Scarcity: How many other tugboats could have done this?
            scarcity_score = 1.0 / (len(viable) + 0.1)
            
            # 3. Efficiency: HP waste
            total_hp = sum(tugboat_hp[k] for k in t_ids)
            hp_eff = task_min_hp[t_idx] / total_hp
            
            # 4. Progress-based Urgency
            urgency = (task_tw_upper[t_idx] - 0) / planning_horizon 
            urgency_score = 1.0 / (urgency + 0.1)

            priority = (slack_score * risk_weight + 
                        hp_eff * fuel_weight * 5.0 + 
                        scarcity_score * 2.0 +
                        urgency_score * (1.0 + completion_rate))
            
            task_candidates.append({
                'task_id': tid,
                'tugboats': t_ids,
                'start_time': s_time,
                'priority': priority
            })

    if not task_candidates:
        return None, algorithm_data

    # Robust Selection: Sort and use Restricted Candidate List (RCL)
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    
    # Pick from top min(3, len) to avoid deterministic traps
    rcl_size = min(3, len(task_candidates))
    selected = random.choice(task_candidates[:rcl_size])
    
    # Create Operator
    t_ids = selected['tugboats']
    tid = selected['task_id']
    st = selected['start_time']
    
    # Determine if Append is valid or if we need to use position (usually append for greedy)
    # We use Append if the tugboats are currently free at the calculated start time
    is_append_possible = True
    for k in t_ids:
        if current_solution.routes[k] and st < tugboat_end_times[k]:
            is_append_possible = False
            break
            
    if is_append_possible:
        operator = AppendTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=tid,
            start_time=st
        )
    else:
        # Fallback to insertion at the end of current routes
        positions = [len(current_solution.routes[k]) for k in t_ids]
        operator = InsertTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=tid,
            positions=positions if len(positions) > 1 else positions[0],
            start_time=st
        )

    return operator, algorithm_data