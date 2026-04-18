from src.problems.mtrsp.components import *
import random
import string

def fuel_aware_feasible_m9x4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Corrected fuel-efficient heuristic with comprehensive feasibility checks:
    - Validates fuel capacity constraints for all tugboat assignments
    - Ensures planning horizon compliance
    - Verifies time window feasibility for collaborative tasks
    - Implements robust constraint checking before operator creation
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    current_solution = problem_state['current_solution']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Get assigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Calculate current fuel consumption for each tugboat
    def calculate_tugboat_fuel_consumption(tugboat_id):
        """Calculate total fuel consumption for a tugboat in current solution."""
        route = current_solution.routes[tugboat_id]
        if not route:
            return 0.0
        
        total_fuel = 0.0
        k = tugboat_id
        
        # Service fuel
        for task_id in route:
            task_idx = task_id - 1
            service_fuel = tugboat_alpha[k] * tugboat_horsepower[k] * task_service_time[task_idx]
            total_fuel += service_fuel
        
        # Travel fuel
        prev_node = 0  # Start from depot
        for task_id in route:
            travel_time = time_matrix.get(f'{prev_node}_{task_id}', 0)
            travel_fuel = tugboat_beta[k] * tugboat_horsepower[k] * travel_time
            total_fuel += travel_fuel
            prev_node = task_id
        
        # Return to depot
        travel_time = time_matrix.get(f'{prev_node}_{num_tasks+1}', 0)
        travel_fuel = tugboat_beta[k] * tugboat_horsepower[k] * travel_time
        total_fuel += travel_fuel
        
        return total_fuel
    
    # Calculate tugboat state
    tugboat_fuel_used = [calculate_tugboat_fuel_consumption(k) for k in range(num_tugboats)]
    tugboat_last_task_end = [0.0] * num_tugboats
    
    for k, route in enumerate(current_solution.routes):
        if route:
            last_task = route[-1]
            last_task_idx = last_task - 1
            if last_task in current_solution.task_start_times:
                tugboat_last_task_end[k] = (current_solution.task_start_times[last_task] + 
                                           task_service_time[last_task_idx])
    
    # Feasibility check function for tugboat-task assignment
    def is_tugboat_task_feasible(tugboat_id, task_id, start_time):
        """
        Check if assigning task to tugboat is feasible considering:
        - Fuel capacity
        - Time windows
        - Planning horizon
        """
        k = tugboat_id
        task_idx = task_id - 1
        
        # Calculate additional fuel needed
        service_fuel = tugboat_alpha[k] * tugboat_horsepower[k] * task_service_time[task_idx]
        
        # Travel fuel (from last position to task and task to depot)
        if current_solution.routes[k]:
            last_task = current_solution.routes[k][-1]
            travel_to_task_time = time_matrix.get(f'{last_task}_{task_id}', 0)
        else:
            travel_to_task_time = time_matrix.get(f'0_{task_id}', 0)
        
        travel_from_task_time = time_matrix.get(f'{task_id}_{num_tasks+1}', 0)
        
        travel_fuel = tugboat_beta[k] * tugboat_horsepower[k] * (travel_to_task_time + travel_from_task_time)
        
        # Check fuel capacity
        total_fuel_needed = tugboat_fuel_used[k] + service_fuel + travel_fuel
        if total_fuel_needed > tugboat_fuel_capacity[k]:
            return False
        
        # Check time window
        if start_time < task_time_window_lower[task_idx] or start_time > task_time_window_upper[task_idx]:
            return False
        
        # Check planning horizon
        completion_time = start_time + task_service_time[task_idx]
        if completion_time > planning_horizon:
            return False
        
        return True
    
    # Score unassigned tasks based on fuel efficiency and feasibility
    def calculate_task_score(task_id):
        """Score task considering fuel efficiency and feasibility."""
        task_idx = task_id - 1
        required_tugs = task_max_tugs[task_idx]
        min_hp = task_min_horsepower[task_idx]
        service_time = task_service_time[task_idx]
        tw_lower = task_time_window_lower[task_idx]
        tw_upper = task_time_window_upper[task_idx]
        
        # Find feasible tugboat combinations
        tugboat_candidates = []
        for k in range(num_tugboats):
            # Calculate earliest feasible start time for this tugboat
            last_end_time = tugboat_last_task_end[k]
            if current_solution.routes[k]:
                last_task = current_solution.routes[k][-1]
                travel_time = time_matrix.get(f'{last_task}_{task_id}', 0)
            else:
                travel_time = time_matrix.get(f'0_{task_id}', 0)
            
            earliest_start = max(last_end_time + travel_time, tw_lower)
            
            # Check if feasible
            if earliest_start <= tw_upper and is_tugboat_task_feasible(k, task_id, earliest_start):
                fuel_rate = tugboat_alpha[k] * tugboat_horsepower[k]
                efficiency = tugboat_horsepower[k] / fuel_rate if fuel_rate > 0 else 0
                
                tugboat_candidates.append({
                    'id': k,
                    'hp': tugboat_horsepower[k],
                    'efficiency': efficiency,
                    'earliest_start': earliest_start,
                    'workload': len(current_solution.routes[k])
                })
        
        if len(tugboat_candidates) < required_tugs:
            return None  # Not enough feasible tugboats
        
        # Sort by efficiency and workload
        tugboat_candidates.sort(key=lambda x: (x['efficiency'], -x['workload']), reverse=True)
        
        # Select best tugboats
        selected = []
        total_hp = 0
        
        for tug in tugboat_candidates:
            if len(selected) >= required_tugs and total_hp >= min_hp:
                break
            selected.append(tug)
            total_hp += tug['hp']
        
        if len(selected) < required_tugs or total_hp < min_hp:
            return None  # Cannot satisfy requirements
        
        # Calculate common feasible start time
        common_earliest = max(tug['earliest_start'] for tug in selected)
        if common_earliest > tw_upper:
            return None  # No common feasible time window
        
        # Verify all tugboats are still feasible at common start time
        for tug in selected:
            if not is_tugboat_task_feasible(tug['id'], task_id, common_earliest):
                return None
        
        # Calculate score (prefer low fuel, high efficiency)
        total_fuel = sum(tugboat_alpha[tug['id']] * tugboat_horsepower[tug['id']] * service_time 
                        for tug in selected)
        
        tw_width = tw_upper - tw_lower
        compactness = 1.0 / (1.0 + time_matrix.get(f'0_{task_id}', 0))
        
        score = (compactness * 100 + tw_width * 10) / (total_fuel + 1)
        
        return {
            'task_id': task_id,
            'score': score,
            'tugboats': selected,
            'start_time': common_earliest
        }
    
    # Score all unassigned tasks
    feasible_tasks = []
    for task_id in unassigned_tasks:
        task_info = calculate_task_score(task_id)
        if task_info is not None:
            feasible_tasks.append(task_info)
    
    if not feasible_tasks:
        return None, algorithm_data
    
    # Select best task
    feasible_tasks.sort(key=lambda x: x['score'], reverse=True)
    best_task = feasible_tasks[0]
    
    selected_task_id = best_task['task_id']
    selected_tugboats = [tug['id'] for tug in best_task['tugboats']]
    start_time = best_task['start_time']
    
    # Final feasibility verification before creating operator
    task_idx = selected_task_id - 1
    if start_time + task_service_time[task_idx] > planning_horizon:
        return None, algorithm_data
    
    for k in selected_tugboats:
        if not is_tugboat_task_feasible(k, selected_task_id, start_time):
            return None, algorithm_data
    
    # Create operator
    operator = AppendTaskOperator(
        tugboat_ids=selected_tugboats,
        task_id=selected_task_id,
        start_time=start_time
    )
    
    return operator, algorithm_data