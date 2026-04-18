import random
import math

def spatial_temporal_ruin_w2r9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[object, dict]:
    """
    A Ruin-based heuristic that removes a set of related tasks from the current solution.
    Strategy: Ruin-and-Recreate (Removal).
    Logic: Uses 'Shaw Removal' logic adapted for MTRSP-VS, considering spatial distance, 
    time window overlap, and horsepower demand similarity to identify a cluster of tasks 
    to remove, facilitating the escape from local optima.
    """
    from typing import List, Dict, Tuple
    
    current_sol = problem_state.get('current_solution')
    if not current_sol or not current_sol.task_tugboats:
        return None, algorithm_data

    solved_tasks = list(current_sol.task_tugboats.keys())
    if not solved_tasks:
        return None, algorithm_data

    # 1. Hyper-parameters for ruin intensity
    # Determine how many tasks to remove (ruin_size)
    num_to_remove = kwargs.get('ruin_size', max(1, int(len(solved_tasks) * 0.2)))
    num_to_remove = min(num_to_remove, len(solved_tasks))
    
    # Determinism parameter (p). Higher p = more deterministic removal of 'related' tasks.
    p = kwargs.get('determinism', 3)

    # 2. Select a seed task randomly from the solved set
    seed_task = random.choice(solved_tasks)
    removed_tasks = [seed_task]
    
    # 3. Relatedness function between task i and task j
    # Components: Distance, Time, and HP Demand
    dist_matrix = problem_state['distance_matrix']
    tw_lower = problem_state['task_time_window_lower']
    hp_demand = problem_state['task_min_horsepower']
    
    def calculate_relatedness(i: int, j: int) -> float:
        # Indices are 1-based in tasks, 0-based in lists
        idx_i, idx_j = i - 1, j - 1
        
        # Spatial distance (Exit of i to Entrance of j)
        d_ij = dist_matrix.get(f"{i}_{j}", 50.0) 
        
        # Temporal distance (Start time difference)
        t_i = current_sol.task_start_times.get(i, 0)
        t_j = current_sol.task_start_times.get(j, 0)
        time_diff = abs(t_i - t_j)
        
        # HP Demand similarity
        hp_diff = abs(hp_demand[idx_i] - hp_demand[idx_j]) / max(1, hp_demand[idx_i])
        
        # Weighted sum (normalized roughly)
        return 1.0 * d_ij + 2.0 * time_diff + 10.0 * hp_diff

    # 4. Iteratively find related tasks to remove
    remaining_solved = [t for t in solved_tasks if t != seed_task]
    
    while len(removed_tasks) < num_to_remove and remaining_solved:
        # Pick a task already in the removed set to find neighbors for
        reference_task = random.choice(removed_tasks)
        
        # Sort remaining solved tasks by relatedness to reference_task
        remaining_solved.sort(key=lambda x: calculate_relatedness(reference_task, x))
        
        # Select using a randomized power law (biased towards most related)
        idx = int(random.random()**p * len(remaining_solved))
        task_to_remove = remaining_solved.pop(idx)
        removed_tasks.append(task_to_remove)

    # 5. Execute removal using a 'RemovalOperator' 
    # Since the prompt requires returning a TargetOperatorType, and we only have 
    # Append/Insert provided, we simulate the "Ruin" by returning a modified Solution 
    # directly or an operator that clears these tasks.
    # Given the framework constraints, we will define a simple Removal logic.
    
    class MultiTaskRemovalOperator:
        def __init__(self, tasks_to_remove: List[int]):
            self.tasks_to_remove = tasks_to_remove
            
        def run(self, solution):
            new_routes = []
            for route in solution.routes:
                new_routes.append([t for t in route if t not in self.tasks_to_remove])
            
            new_task_tugboats = {t: tugs for t, tugs in solution.task_tugboats.items() if t not in self.tasks_to_remove}
            new_task_start_times = {t: tm for t, tm in solution.task_start_times.items() if t not in self.tasks_to_remove}
            new_task_service_speeds = {t: spd for t, spd in solution.task_service_speeds.items() if t not in self.tasks_to_remove}
            
            # Clean transit speeds
            new_transit_speeds = {}
            for (k, i, j), val in solution.transit_speeds.items():
                # Only keep if neither i nor j are removed tasks
                # Note: i or j can be -1 or num_tasks (depots)
                if i not in self.tasks_to_remove and j not in self.tasks_to_remove:
                    # We also need to ensure the arc still exists in the new route
                    # For simplicity in this heuristic, we regenerate transit links 
                    # based on the new route sequence
                    pass 
            
            # Reconstruct transit speeds for the new routes to ensure consistency
            final_transit_speeds = {}
            n = solution.num_tasks
            for k, route in enumerate(new_routes):
                prev = -1
                for node in route:
                    final_transit_speeds[(k, prev, node)] = 1 # Default to medium
                    prev = node
                if len(route) >= 0:
                    final_transit_speeds[(k, prev, n)] = 1
            
            from __main__ import Solution # Assuming Solution is in scope
            return Solution(
                routes=new_routes,
                task_tugboats=new_task_tugboats,
                task_start_times=new_task_start_times,
                task_service_speeds=new_task_service_speeds,
                transit_speeds=final_transit_speeds,
                num_tasks=solution.num_tasks
            )

    # Return the Operator and updated algorithm data
    algorithm_data['last_removed_tasks'] = removed_tasks
    return MultiTaskRemovalOperator(removed_tasks), algorithm_data