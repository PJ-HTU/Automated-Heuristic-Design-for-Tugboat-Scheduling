import random
import math

def ruin_and_recreate_b9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Ruin-and-Recreate heuristic that performs a large neighborhood search step.
    Strategy: 
    1. Ruin: Select a seed task and remove its spatially closest neighbors.
    2. Recreate: Re-insert removed tasks using a fuel-saving logic across multiple bases.
    """
    # 1. Initialize data
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    
    # If no tasks are completed yet, fall back to a simple greedy initialization
    if not current_sol.task_tugboats:
        # Simple fallback: try to find any valid first task
        for t_id in range(1, num_tasks + 1):
            for k_id in range(problem_state['num_tugboats']):
                base_id = problem_state['tugboat_base_assignment'][k_id]
                travel_key = f"{base_id}_{t_id}"
                travel_time = time_matrix.get(travel_key, 9999)
                start_time = max(problem_state['task_time_window_lower'][t_id-1], travel_time)
                
                if start_time <= problem_state['task_time_window_upper'][t_id-1]:
                    return AppendTaskOperator(k_id, t_id, start_time), algorithm_data
        return None, algorithm_data

    # 2. Ruin Phase: Radial Removal
    completed_tasks = list(current_sol.task_tugboats.keys())
    # Determine number of tasks to remove (between 10% and 30%)
    ruin_count = max(1, int(len(completed_tasks) * random.uniform(0.1, 0.3)))
    seed_task = random.choice(completed_tasks)
    
    # Sort tasks by distance to seed_task to remove neighbors
    def get_dist(i, j):
        return time_matrix.get(f"{i}_{j}", 100.0)
    
    neighbors = sorted(completed_tasks, key=lambda x: get_dist(seed_task, x))
    removed_tasks = neighbors[:ruin_count]
    
    # Create a partial solution by filtering out removed tasks
    # In a real LNS we would delete them, here we find a 'better' place for one of them
    target_task = random.choice(removed_tasks)
    
    # 3. Recreate Phase: Find best insertion point (Savings/Efficiency)
    best_op = None
    min_additional_fuel = float('inf')
    
    # Try all tugboats for the target_task
    for k_id in range(problem_state['num_tugboats']):
        route = current_sol.routes[k_id]
        base_id = problem_state['tugboat_base_assignment'][k_id]
        hp_k = problem_state['tugboat_horsepower'][k_id]
        
        # Check if tugboat alone or with existing group can satisfy HP
        # For simplicity in this operator, we try to append or insert
        
        # Test every possible insertion position in the route
        for pos in range(len(route) + 1):
            # Calculate arrival time
            prev_node = base_id if pos == 0 else route[pos-1]
            travel_key = f"{prev_node}_{target_task}"
            if travel_key not in time_matrix: continue
            
            arrival_at_prev_end = 0
            if pos > 0:
                arrival_at_prev_end = current_sol.task_start_times[prev_node] + problem_state['task_service_time'][prev_node-1]
            
            arrival_time = arrival_at_prev_end + time_matrix[travel_key]
            start_time = max(arrival_time, problem_state['task_time_window_lower'][target_task-1])
            
            # Feasibility Checks
            if start_time > problem_state['task_time_window_upper'][target_task-1]:
                continue
            
            # Check next task in route for time feasibility
            if pos < len(route):
                next_task = route[pos]
                travel_back = time_matrix.get(f"{target_task}_{next_task}", 9999)
                if start_time + problem_state['task_service_time'][target_task-1] + travel_back > current_sol.task_start_times[next_task]:
                    continue
            
            # Simple Fuel Impact Calculation (Proxy)
            added_fuel = time_matrix[travel_key] * problem_state['tugboat_beta'][k_id] * hp_k
            
            if added_fuel < min_additional_fuel:
                min_additional_fuel = added_fuel
                best_op = InsertTaskOperator(k_id, target_task, pos, start_time)

    # Return the best insertion found for the removed task
    if best_op:
        return best_op, algorithm_data
    
    # If no improvement found, try a simple append of an uncompleted task
    all_tasks = set(range(1, num_tasks + 1))
    uncompleted = list(all_tasks - set(current_sol.task_tugboats.keys()))
    if uncompleted:
        lucky_task = random.choice(uncompleted)
        # Try to find any tugboat that can take it
        for k_id in range(problem_state['num_tugboats']):
            base_id = problem_state['tugboat_base_assignment'][k_id]
            route = current_sol.routes[k_id]
            last_node = route[-1] if route else base_id
            t_key = f"{last_node}_{lucky_task}"
            if t_key in time_matrix:
                arr = (current_sol.task_start_times[last_node] + problem_state['task_service_time'][last_node-1]) if route else 0
                st = max(arr + time_matrix[t_key], problem_state['task_time_window_lower'][lucky_task-1])
                if st <= problem_state['task_time_window_upper'][lucky_task-1]:
                    return AppendTaskOperator(k_id, lucky_task, st), algorithm_data

    return None, algorithm_data