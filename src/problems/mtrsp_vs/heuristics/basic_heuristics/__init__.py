import random
import math

class RemoveTaskOperator:
    """Removes a task from all tugboat routes it is assigned to and cleans up related state."""
    def __init__(self, task_id: int):
        self.task_id = task_id

    def run(self, solution):
        num_tasks = solution.num_tasks
        new_routes = [route[:] for route in solution.routes]
        new_task_tugboats = {tid: tugs[:] for tid, tugs in solution.task_tugboats.items()}
        new_task_start_times = solution.task_start_times.copy()
        new_task_service_speeds = solution.task_service_speeds.copy()
        new_transit_speeds = solution.transit_speeds.copy()

        # Find which tugboats serve this task
        tugs_to_modify = new_task_tugboats.get(self.task_id, [])

        for k in tugs_to_modify:
            route = new_routes[k]
            if self.task_id not in route:
                continue
            
            idx = route.index(self.task_id)
            prev_node = route[idx - 1] if idx > 0 else -1
            next_node = route[idx + 1] if idx < len(route) - 1 else num_tasks
            
            # Remove old arcs
            new_transit_speeds.pop((k, prev_node, self.task_id), None)
            new_transit_speeds.pop((k, self.task_id, next_node), None)
            
            # Remove task
            route.pop(idx)
            
            # Link previous and next nodes if both exist
            if prev_node != -1 and next_node != num_tasks:
                # Default to medium speed (1) for the new connection
                new_transit_speeds[(k, prev_node, next_node)] = 1

        # Clean up task-specific global data
        new_task_tugboats.pop(self.task_id, None)
        new_task_start_times.pop(self.task_id, None)
        new_task_service_speeds.pop(self.task_id, None)

        from main_code import Solution
        return Solution(
            routes=new_routes,
            task_tugboats=new_task_tugboats,
            task_start_times=new_task_start_times,
            task_service_speeds=new_task_service_speeds,
            transit_speeds=new_transit_speeds,
            num_tasks=num_tasks
        )

def worst_removal_lns_q9w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Worst-Removal (Destroy) operator for LNS.
    Identifies tasks with high fuel consumption or time usage and removes them.
    """
    sol = problem_state['current_solution']
    solved_tasks = list(sol.task_tugboats.keys())
    
    if not solved_tasks:
        return None, algorithm_data

    # Calculate removal gain (approximate fuel saved) for each task
    task_costs = []
    for s_id in solved_tasks:
        # Service Fuel = alpha * HP * dist * speed_coeff
        speed_idx = sol.task_service_speeds[s_id]
        dist_s = problem_state['task_service_distance'][s_id - 1]
        p_coeff = problem_state['speed_power_coefficients'][speed_idx]
        
        # Add a heuristic component for 'temporal' cost (time window tightness)
        tw_width = problem_state['task_time_window_upper'][s_id - 1] - problem_state['task_time_window_lower'][s_id - 1]
        temporal_penalty = 1.0 / (tw_width + 0.1)
        
        fuel_cost = 0
        for k_id in sol.task_tugboats[s_id]:
            hp = problem_state['tugboat_horsepower'][k_id]
            alpha = problem_state['tugboat_alpha'][k_id]
            fuel_cost += alpha * hp * dist_s * p_coeff
            
        task_costs.append((s_id, fuel_cost * temporal_penalty))

    # Sort by cost descending
    task_costs.sort(key=lambda x: x[1], reverse=True)
    
    # Stochastic 'worst' selection (Shaw removal style)
    p = kwargs.get('removal_determinism', 3)
    idx = int(math.pow(random.random(), p) * len(task_costs))
    target_task = task_costs[min(idx, len(task_costs)-1)][0]

    # Create the removal operator
    operator = RemoveTaskOperator(task_id=target_task)
    
    # Update algorithm data for tracking
    if 'removed_count' not in algorithm_data:
        algorithm_data['removed_count'] = 0
    algorithm_data['removed_count'] += 1
    algorithm_data['last_removed_task'] = target_task

    return operator, algorithm_data