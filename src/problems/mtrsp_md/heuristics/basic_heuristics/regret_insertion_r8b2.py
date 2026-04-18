import math

def regret_insertion_r8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Regret-2 Insertion heuristic that prioritizes tasks based on the cost difference 
    between the best and second-best insertion options across all tugboats.
    """
    from copy import deepcopy

    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unassigned tasks
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    task_insertion_options = []

    for task_id in unassigned_tasks:
        feasible_insertions = []
        
        # Evaluate every tugboat for this task
        for k in range(num_tugboats):
            base_id = tug_base[k]
            route = current_sol.routes[k]
            
            # Check if this tugboat alone can satisfy HP (simplified for this heuristic step)
            if tug_hp[k] < task_min_hp[task_id - 1]:
                continue
                
            # Evaluate all possible insertion positions in the current route
            for pos in range(len(route) + 1):
                # Calculate arrival time and fuel
                current_time = 0
                current_fuel = 0
                prev_node = base_id
                
                temp_route = route[:pos] + [task_id] + route[pos:]
                is_feasible = True
                
                for node_idx, node in enumerate(temp_route):
                    # Travel to node
                    travel_key = f"{prev_node}_{node}"
                    if travel_key not in time_matrix:
                        is_feasible = False; break
                    
                    travel_time = time_matrix[travel_key]
                    arrival_time = max(current_time + travel_time, tw_lower[node-1])
                    
                    # Time Window Check
                    if arrival_time > tw_upper[node-1]:
                        is_feasible = False; break
                    
                    # Fuel Check (Travel)
                    current_fuel += travel_time * beta[k] * tug_hp[k]
                    # Fuel Check (Service)
                    current_fuel += service_times[node-1] * alpha[k] * tug_hp[k]
                    
                    current_time = arrival_time + service_times[node-1]
                    prev_node = node
                
                # Check return to base
                if is_feasible:
                    return_key = f"{prev_node}_{num_tasks + abs(base_id)}"
                    if return_key in time_matrix:
                        current_fuel += time_matrix[return_key] * beta[k] * tug_hp[k]
                        if current_fuel > fuel_cap[k]:
                            is_feasible = False
                    else:
                        is_feasible = False
                
                if is_feasible:
                    # Cost = Fuel consumption of this tugboat's whole route
                    feasible_insertions.append({
                        'tug_id': k,
                        'pos': pos,
                        'cost': current_fuel,
                        'start_time': max(tw_lower[task_id-1], 0) # Simplified
                    })
        
        if feasible_insertions:
            # Sort by cost ascending
            feasible_insertions.sort(key=lambda x: x['cost'])
            best_cost = feasible_insertions[0]['cost']
            # Regret-2: Difference between 2nd best and best. If no 2nd best, regret is large.
            regret = (feasible_insertions[1]['cost'] - best_cost) if len(feasible_insertions) > 1 else (best_cost + 5000)
            
            task_insertion_options.append({
                'task_id': task_id,
                'regret': regret,
                'best_option': feasible_insertions[0]
            })

    if not task_insertion_options:
        return None, algorithm_data

    # 3. Select task with MAX regret (the one we'll lose most on if we don't pick its best spot)
    task_to_insert = max(task_insertion_options, key=lambda x: x['regret'])
    best_opt = task_to_insert['best_option']
    
    # 4. Create Operator
    from mtrsp_md_framework import InsertTaskOperator # Assuming framework availability
    
    # In some environments, we might need to reference the class directly if not imported
    try:
        op = InsertTaskOperator(
            tugboat_ids=[best_opt['tug_id']],
            task_id=task_to_insert['task_id'],
            positions=[best_opt['pos']],
            start_time=best_opt['start_time']
        )
    except:
        # Fallback to manual instantiation if types are tricky in hyper-heuristic env
        class ManualInsert:
            def __init__(self, t, i, p, s):
                self.tugboat_ids = [t]; self.task_id = i; self.positions = [p]; self.start_time = s
            def run(self, sol):
                # Simplified internal logic matching framework
                new_routes = [r[:] for r in sol.routes]
                new_routes[self.tugboat_ids[0]].insert(self.positions[0], self.task_id)
                new_task_tugboats = {tid: tgs[:] for tid, tgs in sol.task_tugboats.items()}
                new_task_tugboats[self.task_id] = self.tugboat_ids
                new_times = sol.task_start_times.copy()
                new_times[self.task_id] = self.start_time
                return type(sol)(new_routes, new_task_tugboats, new_times, sol.tugboat_base_assignment, sol.num_tasks, sol.num_bases)
        op = ManualInsert(best_opt['tug_id'], task_to_insert['task_id'], best_opt['pos'], best_opt['start_time'])

    return op, algorithm_data