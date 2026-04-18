from src.problems.mtrsp.components import *
import random

def adaptive_regret_cluster_k7m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Adaptive regret-based heuristic with spatial-temporal clustering:
    1. Uses regret metric to identify critical tasks (tasks that are hard to schedule later)
    2. Dynamically switches between fuel-minimal and load-balancing tugboat selection
    3. Exploits spatial-temporal synergies for route construction
    4. Adapts strategy based on solution progress and remaining capacity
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
    
    # Calculate tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    tugboat_workload = [0] * num_tugboats
    
    for tug_id in range(num_tugboats):
        route = current_solution.routes[tug_id]
        tugboat_workload[tug_id] = len(route)
        
        if route:
            current_time = 0.0
            current_loc = 0
            
            for task_id in route:
                t_idx = task_id - 1
                travel_time = time_matrix.get(f'{current_loc}_{task_id}', 0.0)
                travel_fuel = tugboat_beta[tug_id] * tugboat_hp[tug_id] * travel_time
                
                start_time = current_solution.task_start_times.get(task_id, current_time + travel_time)
                service_fuel = tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[t_idx]
                
                tugboat_fuel_used[tug_id] += travel_fuel + service_fuel
                current_time = start_time + task_service_time[t_idx]
                current_loc = task_id
            
            tugboat_end_times[tug_id] = current_time
            tugboat_end_locations[tug_id] = current_loc
    
    # Adaptive mode selection based on solution progress
    progress_ratio = len(assigned_tasks) / num_tasks
    avg_fuel_usage = sum(tugboat_fuel_used[k] / tugboat_fuel_cap[k] for k in range(num_tugboats)) / num_tugboats
    
    # Switch to load-balancing mode if fuel is tight or progress is slow
    use_load_balancing = avg_fuel_usage > 0.6 or progress_ratio < 0.3
    
    def calculate_fuel_consumption(tug_id, task_id, start_time):
        """Calculate total fuel consumption for assigning task to tugboat"""
        t_idx = task_id - 1
        
        travel_time = time_matrix.get(f'{tugboat_end_locations[tug_id]}_{task_id}', 0.0)
        return_time = time_matrix.get(f'{task_id}_{num_tasks + 1}', 0.0)
        
        travel_fuel = tugboat_beta[tug_id] * tugboat_hp[tug_id] * (travel_time + return_time)
        service_fuel = tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[t_idx]
        
        return travel_fuel + service_fuel
    
    def is_tugboat_feasible(tug_id, task_id, start_time):
        """Check if tugboat can feasibly serve the task"""
        t_idx = task_id - 1
        
        # Fuel check
        fuel_needed = calculate_fuel_consumption(tug_id, task_id, start_time)
        if tugboat_fuel_used[tug_id] + fuel_needed > tugboat_fuel_cap[tug_id]:
            return False
        
        # Time window check
        if start_time < task_tw_lower[t_idx] or start_time > task_tw_upper[t_idx]:
            return False
        
        # Planning horizon check
        if start_time + task_service_time[t_idx] > planning_horizon:
            return False
        
        return True
    
    def find_best_tugboat_combination(task_id):
        """Find best tugboat combination using adaptive strategy"""
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Get feasible tugboats
        feasible_tugs = []
        for tug_id in range(num_tugboats):
            travel_time = time_matrix.get(f'{tugboat_end_locations[tug_id]}_{task_id}', 0.0)
            earliest_arrival = tugboat_end_times[tug_id] + travel_time
            earliest_start = max(earliest_arrival, task_tw_lower[t_idx])
            
            if is_tugboat_feasible(tug_id, task_id, earliest_start):
                feasible_tugs.append({
                    'id': tug_id,
                    'hp': tugboat_hp[tug_id],
                    'earliest_start': earliest_start,
                    'workload': tugboat_workload[tug_id],
                    'fuel_remaining': tugboat_fuel_cap[tug_id] - tugboat_fuel_used[tug_id],
                    'fuel_efficiency': tugboat_hp[tug_id] / (tugboat_alpha[tug_id] + tugboat_beta[tug_id])
                })
        
        if not feasible_tugs:
            return None
        
        # Try single tugboat first
        single_candidates = [t for t in feasible_tugs if t['hp'] >= required_hp]
        
        if single_candidates:
            if use_load_balancing:
                # Prefer tugboats with lower workload and good fuel reserves
                single_candidates.sort(key=lambda x: (x['workload'], -x['fuel_remaining']))
            else:
                # Prefer minimal excess horsepower
                single_candidates.sort(key=lambda x: (x['hp'] - required_hp, x['workload']))
            
            best = single_candidates[0]
            return {
                'tugboats': [best['id']],
                'earliest_start': best['earliest_start'],
                'total_hp': best['hp'],
                'excess_hp': best['hp'] - required_hp
            }
        
        # Try multiple tugboats
        if max_tugs > 1:
            from itertools import combinations
            
            best_combo = None
            best_score = float('inf')
            
            for r in range(2, min(max_tugs + 1, len(feasible_tugs) + 1)):
                for combo in combinations(feasible_tugs, r):
                    total_hp = sum(t['hp'] for t in combo)
                    
                    if total_hp >= required_hp:
                        max_earliest = max(t['earliest_start'] for t in combo)
                        
                        # Check if all tugboats can start at the same time
                        all_feasible = all(is_tugboat_feasible(t['id'], task_id, max_earliest) for t in combo)
                        
                        if all_feasible and max_earliest <= task_tw_upper[t_idx]:
                            excess_hp = total_hp - required_hp
                            total_workload = sum(t['workload'] for t in combo)
                            
                            if use_load_balancing:
                                score = total_workload * 10 + excess_hp
                            else:
                                score = excess_hp * 10 + total_workload
                            
                            if score < best_score:
                                best_score = score
                                best_combo = {
                                    'tugboats': [t['id'] for t in combo],
                                    'earliest_start': max_earliest,
                                    'total_hp': total_hp,
                                    'excess_hp': excess_hp
                                }
            
            return best_combo
        
        return None
    
    def calculate_regret_score(task_id):
        """
        Calculate regret: difference between best and second-best assignment options.
        High regret means task should be scheduled now (few alternatives).
        """
        combo = find_best_tugboat_combination(task_id)
        if not combo:
            return -1, None
        
        # Calculate urgency factors
        t_idx = task_id - 1
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        time_until_deadline = task_tw_upper[t_idx] - combo['earliest_start']
        
        # Regret components
        urgency = 1.0 / (tw_width + 0.1)  # Tight windows = high urgency
        deadline_pressure = 1.0 / (time_until_deadline + 0.1)  # Close to deadline = high pressure
        
        # Spatial clustering bonus: favor tasks near current tugboat positions
        min_travel = min(time_matrix.get(f'{tugboat_end_locations[k]}_{task_id}', 999) 
                        for k in combo['tugboats'])
        spatial_bonus = 1.0 / (min_travel + 0.1)
        
        # Fuel efficiency penalty for high excess HP
        fuel_penalty = combo['excess_hp'] / (combo['total_hp'] + 1)
        
        # Combined regret score
        regret = urgency * 3.0 + deadline_pressure * 2.0 + spatial_bonus * 2.0 - fuel_penalty * 1.0
        
        return regret, combo
    
    # Calculate regret scores for all unassigned tasks
    task_regrets = []
    for task_id in unassigned_tasks:
        regret, combo = calculate_regret_score(task_id)
        if regret > 0 and combo:
            task_regrets.append((task_id, regret, combo))
    
    if not task_regrets:
        return None, algorithm_data
    
    # Select task with highest regret
    task_regrets.sort(key=lambda x: -x[1])
    selected_task_id, _, best_combo = task_regrets[0]
    
    tugboat_ids = best_combo['tugboats']
    start_time = best_combo['earliest_start']
    
    # Create operator (use append for simplicity and efficiency)
    operator = AppendTaskOperator(
        tugboat_ids=tugboat_ids if len(tugboat_ids) > 1 else tugboat_ids[0],
        task_id=selected_task_id,
        start_time=start_time
    )
    
    return operator, algorithm_data