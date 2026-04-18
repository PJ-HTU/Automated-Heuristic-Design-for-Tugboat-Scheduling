from src.problems.mtrsp.components import *
import random

def fuel_optimized_early_pack_m3r8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #34 that focuses on:
    1. Early scheduling to maximize task completion
    2. Fuel-efficient tugboat selection (minimal excess horsepower)
    3. Tight temporal-spatial clustering
    4. Aggressive collaborative task handling
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Task properties (0-indexed in data)
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    # Tugboat properties
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Calculate current tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats  # 0 = depot
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for tugboat_id in range(num_tugboats):
        route = current_solution.routes[tugboat_id]
        if route:
            current_time = 0.0
            current_loc = 0
            
            for task_id in route:
                # Travel to task
                travel_time = time_matrix.get(f'{current_loc}_{task_id}', 0.0)
                travel_fuel = tugboat_beta[tugboat_id] * tugboat_hp[tugboat_id] * travel_time
                
                # Service task
                start_time = current_solution.task_start_times.get(task_id, current_time + travel_time)
                service_fuel = tugboat_alpha[tugboat_id] * tugboat_hp[tugboat_id] * task_service_time[task_id - 1]
                
                tugboat_fuel_used[tugboat_id] += travel_fuel + service_fuel
                current_time = start_time + task_service_time[task_id - 1]
                current_loc = task_id
            
            tugboat_end_times[tugboat_id] = current_time
            tugboat_end_locations[tugboat_id] = current_loc
    
    # Priority scoring: favor early, fuel-efficient, and feasible tasks
    def calculate_task_priority(task_id):
        t_idx = task_id - 1
        
        # Early time window bonus (favor tasks that can start soon)
        early_bonus = 1.0 / (task_tw_lower[t_idx] + 0.1)
        
        # Tight time window penalty (harder to schedule)
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        urgency = 1.0 / (tw_width + 0.1)
        
        # Find minimum excess horsepower tugboat combination
        min_excess_hp = find_min_excess_hp_combination(task_id)
        fuel_efficiency = 1.0 / (min_excess_hp + 1.0)
        
        # Combined priority (higher is better)
        priority = early_bonus * 2.0 + urgency * 1.5 + fuel_efficiency * 3.0
        
        return priority
    
    def find_min_excess_hp_combination(task_id):
        """Find tugboat combination with minimal excess horsepower"""
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Sort tugboats by horsepower
        tugs_by_hp = sorted(range(num_tugboats), key=lambda k: tugboat_hp[k])
        
        best_excess = float('inf')
        
        # Try single tugboat first
        for tug_id in tugs_by_hp:
            if tugboat_hp[tug_id] >= required_hp:
                excess = tugboat_hp[tug_id] - required_hp
                best_excess = min(best_excess, excess)
        
        # Try combinations if multiple tugboats allowed
        if max_tugs > 1:
            from itertools import combinations
            for r in range(2, min(max_tugs + 1, num_tugboats + 1)):
                for combo in combinations(tugs_by_hp, r):
                    total_hp = sum(tugboat_hp[k] for k in combo)
                    if total_hp >= required_hp:
                        excess = total_hp - required_hp
                        best_excess = min(best_excess, excess)
                        if best_excess == 0:
                            return 0
        
        return best_excess if best_excess != float('inf') else 1000000
    
    # Sort tasks by priority
    task_priorities = [(task_id, calculate_task_priority(task_id)) for task_id in unassigned_tasks]
    task_priorities.sort(key=lambda x: -x[1])  # Descending priority
    
    # Try to schedule high-priority tasks
    best_operator = None
    best_score = -float('inf')
    
    for task_id, priority in task_priorities[:min(10, len(task_priorities))]:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Find best tugboat combination with minimal excess HP
        tugboat_candidates = []
        for tug_id in range(num_tugboats):
            # Check fuel feasibility
            remaining_fuel = tugboat_fuel_cap[tug_id] - tugboat_fuel_used[tug_id]
            
            # Estimate fuel needed
            travel_time = time_matrix.get(f'{tugboat_end_locations[tug_id]}_{task_id}', 0.0)
            return_time = time_matrix.get(f'{task_id}_{num_tasks + 1}', 0.0)
            
            fuel_needed = (tugboat_beta[tug_id] * tugboat_hp[tug_id] * (travel_time + return_time) +
                          tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[t_idx])
            
            if fuel_needed <= remaining_fuel:
                tugboat_candidates.append(tug_id)
        
        if not tugboat_candidates:
            continue
        
        # Sort by horsepower (ascending)
        tugboat_candidates.sort(key=lambda k: tugboat_hp[k])
        
        # Find optimal combination
        best_combo = None
        best_combo_excess = float('inf')
        
        # Single tugboat
        for tug_id in tugboat_candidates:
            if tugboat_hp[tug_id] >= required_hp:
                excess = tugboat_hp[tug_id] - required_hp
                if excess < best_combo_excess:
                    best_combo = [tug_id]
                    best_combo_excess = excess
        
        # Multiple tugboats
        if max_tugs > 1 and len(tugboat_candidates) > 1:
            from itertools import combinations
            for r in range(2, min(max_tugs + 1, len(tugboat_candidates) + 1)):
                for combo in combinations(tugboat_candidates, r):
                    total_hp = sum(tugboat_hp[k] for k in combo)
                    if total_hp >= required_hp:
                        excess = total_hp - required_hp
                        if excess < best_combo_excess:
                            best_combo = list(combo)
                            best_combo_excess = excess
        
        if not best_combo:
            continue
        
        # Calculate earliest feasible start time
        max_arrival = max(tugboat_end_times[k] + time_matrix.get(f'{tugboat_end_locations[k]}_{task_id}', 0.0) 
                         for k in best_combo)
        
        earliest_start = max(max_arrival, task_tw_lower[t_idx])
        
        # Check time window feasibility
        if earliest_start > task_tw_upper[t_idx]:
            continue
        
        # Check planning horizon
        if earliest_start + task_service_time[t_idx] > planning_horizon:
            continue
        
        # Calculate score (favor minimal excess HP and early completion)
        completion_time = earliest_start + task_service_time[t_idx]
        score = priority * 1000 - best_combo_excess * 10 - completion_time
        
        if score > best_score:
            best_score = score
            
            # Determine operator type (append vs insert)
            if all(len(current_solution.routes[k]) == 0 or 
                   earliest_start >= tugboat_end_times[k] + task_service_time[t_idx] 
                   for k in best_combo):
                # Append is safe
                best_operator = AppendTaskOperator(
                    tugboat_ids=best_combo if len(best_combo) > 1 else best_combo[0],
                    task_id=task_id,
                    start_time=earliest_start
                )
            else:
                # Insert at end
                positions = [len(current_solution.routes[k]) for k in best_combo]
                best_operator = InsertTaskOperator(
                    tugboat_ids=best_combo if len(best_combo) > 1 else best_combo[0],
                    task_id=task_id,
                    positions=positions if len(positions) > 1 else positions[0],
                    start_time=earliest_start
                )
    
    return best_operator, algorithm_data