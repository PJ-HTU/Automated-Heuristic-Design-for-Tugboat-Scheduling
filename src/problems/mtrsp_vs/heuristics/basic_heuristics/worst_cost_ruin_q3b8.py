import random

def worst_cost_ruin_q3b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[object, dict]:
    """
    Implements a Worst-Cost Ruin strategy. 
    It identifies tasks currently in the solution that contribute most to fuel consumption 
    per horsepower-hour, removes them to allow for more efficient rescheduling.
    """
    from copy import deepcopy

    class RemoveTaskOperator:
        """Custom operator to remove a task and all its associated assignments."""
        def __init__(self, task_id: int):
            self.task_id = task_id

        def run(self, solution):
            num_tasks = solution.num_tasks
            # Filter routes
            new_routes = [[t for t in route if t != self.task_id] for route in solution.routes]
            
            # Filter task assignments
            new_task_tugboats = {tid: tugs for tid, tugs in solution.task_tugboats.items() if tid != self.task_id}
            new_task_start_times = {tid: val for tid, val in solution.task_start_times.items() if tid != self.task_id}
            new_task_service_speeds = {tid: val for tid, val in solution.task_service_speeds.items() if tid != self.task_id}
            
            # Rebuild transit speeds for affected tugboats
            new_transit_speeds = {}
            for k, route in enumerate(new_routes):
                nodes = [-1] + route + [num_tasks]
                for i in range(len(nodes) - 1):
                    u, v = nodes[i], nodes[i+1]
                    # Try to inherit existing speed or default to medium (1)
                    old_speed = solution.transit_speeds.get((k, u, v), 1)
                    new_transit_speeds[(k, u, v)] = old_speed

            from main_code import Solution # Assuming Solution is in scope or passed
            return Solution(
                routes=new_routes,
                task_tugboats=new_task_tugboats,
                task_start_times=new_task_start_times,
                task_service_speeds=new_task_service_speeds,
                transit_speeds=new_transit_speeds,
                num_tasks=num_tasks
            )

    current_sol = problem_state['current_solution']
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    if not solved_tasks:
        # If no tasks are solved, return a dummy modification to algorithm_data
        return None, algorithm_data

    # Calculate removal "cost" for each task (Fuel consumption contribution)
    task_costs = []
    for tid in solved_tasks:
        tugs = current_sol.task_tugboats[tid]
        speed_idx = current_sol.task_service_speeds[tid]
        dist = problem_state['task_service_distance'][tid-1]
        v_l = problem_state['speed_values'][speed_idx]
        
        service_fuel = 0
        for k in tugs:
            hp = problem_state['tugboat_horsepower'][k]
            alpha = problem_state['tugboat_alpha'][k]
            # Approximate fuel: alpha * hp * dist * (v^2/1000)
            service_fuel += alpha * hp * dist * (v_l**2 / 1000.0)
        
        # We also consider transit fuel impact (simplified as distance to next/prev)
        task_costs.append((tid, service_fuel))

    # Sort by fuel cost descending
    task_costs.sort(key=lambda x: x[1], reverse=True)
    
    # Selection: deterministic or randomized top-k
    # We choose the "worst" task to remove
    removal_count = max(1, int(len(solved_tasks) * 0.2)) # Remove 20% of tasks
    target_task_id = task_costs[0][0] 
    
    # Store removed tasks in algorithm_data for potential "recreate" heuristics
    if 'removed_tasks_pool' not in algorithm_data:
        algorithm_data['removed_tasks_pool'] = []
    algorithm_data['removed_tasks_pool'].append(target_task_id)

    # Return the operator to remove the worst task
    return RemoveTaskOperator(target_task_id), algorithm_data