import random
import math

def worst_removal_ruin_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[object, dict]:
    """
    Ruin strategy: Worst-Removal.
    Identifies executed tasks that contribute most to fuel consumption or schedule 
    inefficiency and removes them from all assigned tugboat routes.
    """
    current_sol = problem_state['current_solution']
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    if not solved_tasks:
        return None, algorithm_data

    # 1. Calculate the 'cost' of each task in the current solution
    task_costs = {}
    for task_id in solved_tasks:
        # Service Fuel: α_k * HP_k * d_s * (v_l^2 / 1000)
        s_idx = task_id - 1
        speed_idx = current_sol.task_service_speeds[task_id]
        v_l = problem_state['speed_values'][speed_idx]
        rho_l = (v_l / 10.0)**2 # Simplified fuel factor for ranking
        
        service_fuel = 0
        assigned_tugs = current_sol.task_tugboats[task_id]
        for k_id in assigned_tugs:
            service_fuel += (problem_state['tugboat_alpha'][k_id] * 
                             problem_state['tugboat_horsepower'][k_id] * 
                             problem_state['task_service_distance'][s_idx] * 
                             rho_l / 1000.0)
        
        # Transit Fuel: β_k * HP_k * d_ij * (v_l^2 / 1000)
        transit_fuel = 0
        for k_id in assigned_tugs:
            route = current_sol.routes[k_id]
            pos = route.index(task_id)
            
            # From previous
            prev_node = route[pos-1] if pos > 0 else -1 # -1 maps to 0 in distance_matrix logic
            key_to = f"0_{task_id}" if prev_node == -1 else f"{prev_node}_{task_id}"
            dist_to = problem_state['distance_matrix'].get(key_to, 0.0)
            v_to_idx = current_sol.transit_speeds.get((k_id, prev_node, task_id), 1)
            rho_to = (problem_state['speed_values'][v_to_idx] / 10.0)**2
            
            transit_fuel += (problem_state['tugboat_beta'][k_id] * 
                            problem_state['tugboat_horsepower'][k_id] * 
                            dist_to * rho_to / 1000.0)
            
        task_costs[task_id] = service_fuel + transit_fuel

    # 2. Rank tasks by cost (highest first)
    sorted_tasks = sorted(task_costs.items(), key=lambda x: x[1], reverse=True)
    
    # 3. Select a task to remove using a randomized power law (to avoid determinism)
    # determine how many tasks to ruin (default 1 for this operator call)
    determinism_factor = kwargs.get('ruin_determinism', 3)
    idx = int(random.random()**determinism_factor * len(sorted_tasks))
    target_task_id = sorted_tasks[idx][0]

    # 4. Create a specialized Remove Operator (implemented via generating a new Solution)
    # Since the framework requires returning an Operator, we define a removal logic
    class RemoveTaskOperator:
        def __init__(self, task_id_to_remove):
            self.task_id = task_id_to_remove

        def run(self, solution):
            from copy import deepcopy
            new_routes = [r[:] for r in solution.routes]
            new_task_tugs = {tid: tugs[:] for tid, tugs in solution.task_tugboats.items() if tid != self.task_id}
            new_start_times = {tid: t for tid, t in solution.task_start_times.items() if tid != self.task_id}
            new_service_speeds = {tid: s for tid, s in solution.task_service_speeds.items() if tid != self.task_id}
            
            # Rebuild transit speeds and routes
            new_transit_speeds = {}
            for k_id, route in enumerate(new_routes):
                if self.task_id in route:
                    pos = route.index(self.task_id)
                    route.pop(pos)
                    # Re-link transit speeds for the new arc created by removal
                    # This is a simplification; in a real hyper-heuristic, 
                    # one might re-optimize the speed of the new arc
                
                # Re-calculate valid transit keys for the modified route
                curr_node = -1
                for next_node in route:
                    key = (k_id, curr_node, next_node)
                    new_transit_speeds[key] = solution.transit_speeds.get(key, 1)
                    curr_node = next_node
                # Link to depot end
                last_key = (k_id, curr_node, solution.num_tasks)
                new_transit_speeds[last_key] = solution.transit_speeds.get(last_key, 1)

            from __main__ import Solution
            return Solution(
                routes=new_routes,
                task_tugboats=new_task_tugs,
                task_start_times=new_start_times,
                task_service_speeds=new_service_speeds,
                transit_speeds=new_transit_speeds,
                num_tasks=solution.num_tasks
            )

    algorithm_data['last_removed_task'] = target_task_id
    return RemoveTaskOperator(target_task_id), algorithm_data