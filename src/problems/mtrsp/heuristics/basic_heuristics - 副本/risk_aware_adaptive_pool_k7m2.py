from src.problems.mtrsp.components import *
import random
import math

def risk_aware_adaptive_pool_k7m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Risk-aware adaptive pooling heuristic with hybrid scoring.
    
    Core Strategy:
    1. Risk assessment: Quantify scheduling risk for each task based on temporal constraints
    2. Adaptive pooling: Dynamically adjust tugboat collaboration based on current state
    3. Hybrid scoring: Balance fuel efficiency (from algo1) with lookahead (from algo2)
    4. Progressive intensification: Shift from conservative to aggressive as solution matures
    
    Novel Elements:
    - Risk-based task prioritization combining deadline pressure and feasibility window
    - Dynamic tugboat pool formation that considers both current and future availability
    - Fuel-aware lookahead that projects resource depletion impact
    - Adaptive penalty for multi-tugboat assignments based on remaining tasks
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
    
    # Initialize algorithm data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
        algorithm_data['risk_threshold'] = 0.5
        algorithm_data['collaboration_bonus'] = 0.0
    
    algorithm_data['iteration'] += 1
    
    # Calculate progress metrics
    completion_rate = len(assigned_tasks) / num_tasks
    
    # Adaptive parameters based on progress
    if completion_rate < 0.3:
        # Early phase: conservative, fuel-focused
        fuel_weight = 3.5
        lookahead_weight = 2.0
        risk_weight = 1.5
        algorithm_data['collaboration_bonus'] = -20.0  # Penalize collaboration
    elif completion_rate < 0.7:
        # Middle phase: balanced
        fuel_weight = 2.5
        lookahead_weight = 3.0
        risk_weight = 2.5
        algorithm_data['collaboration_bonus'] = -10.0
    else:
        # Late phase: aggressive, deadline-focused
        fuel_weight = 1.0
        lookahead_weight = 2.0
        risk_weight = 4.0
        algorithm_data['collaboration_bonus'] = 0.0  # No penalty
    
    # Calculate tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    tugboat_task_count = [0] * num_tugboats
    
    for tugboat_id in range(num_tugboats):
        route = current_solution.routes[tugboat_id]
        if route:
            current_time = 0.0
            current_loc = 0
            
            for task_id in route:
                travel_time = time_matrix.get(f'{current_loc}_{task_id}', 0.0)
                travel_fuel = tugboat_beta[tugboat_id] * tugboat_hp[tugboat_id] * travel_time
                
                start_time = current_solution.task_start_times.get(task_id, current_time + travel_time)
                service_fuel = tugboat_alpha[tugboat_id] * tugboat_hp[tugboat_id] * task_service_time[task_id - 1]
                
                tugboat_fuel_used[tugboat_id] += travel_fuel + service_fuel
                current_time = start_time + task_service_time[task_id - 1]
                current_loc = task_id
                tugboat_task_count[tugboat_id] += 1
            
            tugboat_end_times[tugboat_id] = current_time
            tugboat_end_locations[tugboat_id] = current_loc
    
    # Helper: Calculate task risk score
    def calculate_task_risk(task_id):
        """
        Quantify scheduling risk: higher risk = more urgent/constrained.
        Combines temporal pressure, feasibility window, and resource scarcity.
        """
        t_idx = task_id - 1
        
        # Temporal risk: narrow time window = higher risk
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        temporal_risk = 1.0 / (tw_width + 0.01)
        
        # Deadline risk: close to deadline = higher risk
        current_time = max(tugboat_end_times) if any(tugboat_end_times) else 0.0
        time_until_deadline = task_tw_upper[t_idx] - current_time
        deadline_risk = 1.0 / (max(time_until_deadline, 0.01))
        
        # Feasibility risk: few compatible tugboats = higher risk
        compatible_count = 0
        for tug_id in range(num_tugboats):
            arrival = tugboat_end_times[tug_id] + time_matrix.get(f'{tugboat_end_locations[tug_id]}_{task_id}', 0.0)
            if arrival <= task_tw_upper[t_idx]:
                compatible_count += 1
        
        feasibility_risk = 1.0 / (compatible_count + 0.1)
        
        # Combined risk score
        risk_score = temporal_risk * 1.5 + deadline_risk * 2.0 + feasibility_risk * 1.0
        
        return risk_score
    
    # Helper: Calculate fuel-aware lookahead
    def calculate_fuel_aware_lookahead(task_id, tugboat_combo, start_time):
        """
        Evaluate future feasibility considering fuel depletion.
        Returns number of future tasks that remain feasible after this assignment.
        """
        t_idx = task_id - 1
        future_feasible = 0
        
        for tug_id in tugboat_combo:
            # Project state after assignment
            new_end_time = start_time + task_service_time[t_idx]
            new_location = task_id
            
            # Calculate fuel consumption for this task
            travel_time = time_matrix.get(f'{tugboat_end_locations[tug_id]}_{task_id}', 0.0)
            task_fuel = (tugboat_beta[tug_id] * tugboat_hp[tug_id] * travel_time +
                        tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[t_idx])
            
            new_fuel_used = tugboat_fuel_used[tug_id] + task_fuel
            
            # Check future tasks
            for future_task in unassigned_tasks:
                if future_task == task_id:
                    continue
                
                f_idx = future_task - 1
                
                # Time feasibility
                future_travel = time_matrix.get(f'{new_location}_{future_task}', 0.0)
                future_arrival = new_end_time + future_travel
                
                if future_arrival > task_tw_upper[f_idx]:
                    continue
                
                # Fuel feasibility with safety margin
                future_fuel_needed = (tugboat_beta[tug_id] * tugboat_hp[tug_id] * future_travel +
                                     tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[f_idx])
                
                return_fuel = tugboat_beta[tug_id] * tugboat_hp[tug_id] * time_matrix.get(f'{future_task}_{num_tasks + 1}', 0.0)
                
                if new_fuel_used + future_fuel_needed + return_fuel <= tugboat_fuel_cap[tug_id] * 0.95:
                    future_feasible += 1
        
        return future_feasible / len(tugboat_combo) if tugboat_combo else 0
    
    # Helper: Find optimal tugboat pool with adaptive strategy
    def find_optimal_pool(task_id):
        """
        Find best tugboat combination using adaptive pooling strategy.
        Balances fuel efficiency with resource availability.
        """
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Evaluate individual tugboats
        viable_tugboats = []
        
        for tug_id in range(num_tugboats):
            # Fuel feasibility check
            travel_time = time_matrix.get(f'{tugboat_end_locations[tug_id]}_{task_id}', 0.0)
            return_time = time_matrix.get(f'{task_id}_{num_tasks + 1}', 0.0)
            
            fuel_needed = (tugboat_beta[tug_id] * tugboat_hp[tug_id] * (travel_time + return_time) +
                          tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[t_idx])
            
            remaining_fuel = tugboat_fuel_cap[tug_id] - tugboat_fuel_used[tug_id]
            
            if fuel_needed > remaining_fuel * 0.93:
                continue
            
            # Time feasibility
            arrival_time = tugboat_end_times[tug_id] + travel_time
            
            if arrival_time > task_tw_upper[t_idx]:
                continue
            
            # Calculate tugboat score
            fuel_efficiency = tugboat_hp[tug_id] / (fuel_needed + 0.01)
            
            # Proximity score
            proximity_score = 1.0 / (travel_time + 0.1)
            
            # Workload balance (prefer less loaded tugboats)
            avg_tasks = sum(tugboat_task_count) / max(sum(1 for x in tugboat_task_count if x > 0), 1)
            workload_score = 1.0 / (abs(tugboat_task_count[tug_id] - avg_tasks) + 1.0)
            
            # Fuel reserve score (prefer tugboats with more fuel remaining)
            fuel_reserve_ratio = remaining_fuel / tugboat_fuel_cap[tug_id]
            
            viable_tugboats.append({
                'id': tug_id,
                'hp': tugboat_hp[tug_id],
                'arrival': arrival_time,
                'fuel_eff': fuel_efficiency,
                'proximity': proximity_score,
                'workload': workload_score,
                'fuel_reserve': fuel_reserve_ratio,
                'fuel_needed': fuel_needed
            })
        
        if not viable_tugboats:
            return None
        
        # Sort by horsepower for efficient pairing
        viable_tugboats.sort(key=lambda x: x['hp'])
        
        best_combo = None
        best_score = -float('inf')
        
        # Try single tugboat (prefer minimal excess HP like algo1)
        for tug in viable_tugboats:
            if tug['hp'] >= required_hp:
                excess_hp = tug['hp'] - required_hp
                
                # Hybrid scoring
                fuel_score = tug['fuel_eff'] * fuel_weight
                proximity_bonus = tug['proximity'] * 25.0
                workload_bonus = tug['workload'] * 15.0
                reserve_bonus = tug['fuel_reserve'] * 20.0
                
                # Penalty for excess horsepower (fuel waste)
                excess_penalty = excess_hp / required_hp * 30.0
                
                score = fuel_score + proximity_bonus + workload_bonus + reserve_bonus - excess_penalty
                
                if score > best_score:
                    best_score = score
                    start_time = max(tug['arrival'], task_tw_lower[t_idx])
                    best_combo = ([tug['id']], start_time)
        
        # Try multi-tugboat combinations if allowed
        if max_tugs > 1 and len(viable_tugboats) > 1:
            from itertools import combinations
            
            for r in range(2, min(max_tugs + 1, len(viable_tugboats) + 1)):
                for combo in combinations(viable_tugboats, r):
                    total_hp = sum(t['hp'] for t in combo)
                    
                    if total_hp < required_hp:
                        continue
                    
                    # Synchronized arrival
                    max_arrival = max(t['arrival'] for t in combo)
                    start_time = max(max_arrival, task_tw_lower[t_idx])
                    
                    if start_time > task_tw_upper[t_idx]:
                        continue
                    
                    # Combined metrics
                    avg_fuel_eff = sum(t['fuel_eff'] for t in combo) / len(combo)
                    avg_proximity = sum(t['proximity'] for t in combo) / len(combo)
                    avg_workload = sum(t['workload'] for t in combo) / len(combo)
                    avg_fuel_reserve = sum(t['fuel_reserve'] for t in combo) / len(combo)
                    
                    excess_hp = total_hp - required_hp
                    
                    # Hybrid scoring with collaboration penalty
                    fuel_score = avg_fuel_eff * fuel_weight
                    proximity_bonus = avg_proximity * 20.0
                    workload_bonus = avg_workload * 12.0
                    reserve_bonus = avg_fuel_reserve * 15.0
                    excess_penalty = excess_hp / required_hp * 25.0
                    
                    # Adaptive collaboration penalty
                    collab_penalty = algorithm_data['collaboration_bonus'] * (len(combo) - 1)
                    
                    score = fuel_score + proximity_bonus + workload_bonus + reserve_bonus - excess_penalty + collab_penalty
                    
                    if score > best_score:
                        best_score = score
                        best_combo = ([t['id'] for t in combo], start_time)
        
        return best_combo
    
    # Evaluate all unassigned tasks
    task_evaluations = []
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        
        # Find optimal tugboat pool
        pool_result = find_optimal_pool(task_id)
        
        if not pool_result:
            continue
        
        tugboat_combo, start_time = pool_result
        
        # Planning horizon check
        if start_time + task_service_time[t_idx] > planning_horizon:
            continue
        
        # Calculate risk score
        risk_score = calculate_task_risk(task_id)
        
        # Calculate fuel-aware lookahead
        lookahead_score = calculate_fuel_aware_lookahead(task_id, tugboat_combo, start_time)
        
        # Fuel efficiency (from algo1 concept)
        total_hp = sum(tugboat_hp[k] for k in tugboat_combo)
        hp_efficiency = task_min_hp[t_idx] / total_hp
        
        # Early scheduling bonus
        early_bonus = 1.0 / (task_tw_lower[t_idx] + 0.1)
        
        # Hybrid priority score
        priority = (risk_score * risk_weight + 
                   lookahead_score * lookahead_weight + 
                   hp_efficiency * fuel_weight * 10.0 +
                   early_bonus * 15.0)
        
        task_evaluations.append({
            'task_id': task_id,
            'tugboats': tugboat_combo,
            'start_time': start_time,
            'priority': priority,
            'risk': risk_score
        })
    
    if not task_evaluations:
        return None, algorithm_data
    
    # Select highest priority task
    task_evaluations.sort(key=lambda x: -x['priority'])
    selected = task_evaluations[0]
    
    # Update risk threshold based on success
    algorithm_data['risk_threshold'] = selected['risk'] * 0.9
    
    # Create operator
    tugboat_ids = selected['tugboats']
    task_id = selected['task_id']
    start_time = selected['start_time']
    
    # Check if append is safe
    can_append = all(
        len(current_solution.routes[k]) == 0 or 
        start_time >= tugboat_end_times[k]
        for k in tugboat_ids
    )
    
    if can_append:
        operator = AppendTaskOperator(
            tugboat_ids=tugboat_ids if len(tugboat_ids) > 1 else tugboat_ids[0],
            task_id=task_id,
            start_time=start_time
        )
    else:
        positions = [len(current_solution.routes[k]) for k in tugboat_ids]
        operator = InsertTaskOperator(
            tugboat_ids=tugboat_ids if len(tugboat_ids) > 1 else tugboat_ids[0],
            task_id=task_id,
            positions=positions if len(positions) > 1 else positions[0],
            start_time=start_time
        )
    
    return operator, algorithm_data