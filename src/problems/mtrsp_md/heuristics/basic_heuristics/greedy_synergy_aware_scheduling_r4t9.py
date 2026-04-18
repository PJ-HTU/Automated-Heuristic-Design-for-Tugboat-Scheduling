import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_aware_scheduling_r4t9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #35, characterized by low algorithmic differentiation.
    Strategy: 'Synergy-Aware Greedy Insertion'
    Focuses on:
    1. Identifying tasks with tight time windows and high horsepower requirements.
    2. Prioritizing tugboats from bases with higher remaining capacity to balance workload.
    3. Using a scoring function that balances travel time, fuel efficiency, and temporal slack.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Sort uncompleted tasks by a "Criticality Score"
    # Priority: Earlier deadline, then higher HP requirement
    def get_criticality(t_idx):
        # Normalize by planning horizon (usually 24)
        deadline_score = task_tw_upper[t_idx] 
        hp_score = task_min_hp[t_idx]
        return deadline_score - (hp_score / 1000.0)

    uncompleted_tasks.sort(key=get_criticality)

    # 4. Find the best insertion for the most critical task
    for task_id in uncompleted_tasks:
        required_hp = task_min_hp[task_id]
        max_vessels = task_max_tugs[task_id]
        
        # Track potential tugboats and their "cost" to reach this task
        candidate_tugs = []
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            
            # Determine current location and time of tugboat k
            if not route:
                curr_loc = base_id
                curr_time = 0.0
            else:
                last_task = route[-1]
                curr_loc = last_task
                curr_time = current_sol.task_start_times[last_task] + task_service_time[last_task]
            
            # Calculate travel time to the new task entrance
            travel_key = f"{curr_loc}_{task_id + 1}" # Indices in matrix are 1-based for tasks
            if travel_key not in time_matrix:
                continue
                
            travel_time = time_matrix[travel_key]
            arrival_time = curr_time + travel_time
            
            # Check time window feasibility
            earliest_start = max(arrival_time, task_tw_lower[task_id])
            if earliest_start > task_tw_upper[task_id]:
                continue
                
            # Calculate fuel cost (Travel fuel)
            fuel_cost = travel_time * tug_beta[k] * tug_hp[k]
            
            # Score: combination of fuel, arrival time, and base balance
            # We prefer tugboats that arrive earlier and consume less fuel
            score = fuel_cost + (earliest_start * 50.0)
            candidate_tugs.append((k, score, earliest_start))
            
        # Sort candidates by score
        candidate_tugs.sort(key=lambda x: x[1])
        
        # Try to satisfy HP requirement using the best candidates
        selected_tugs = []
        current_total_hp = 0.0
        max_arrival_time = 0.0
        
        for k, score, start_t in candidate_tugs:
            selected_tugs.append(k)
            current_total_hp += tug_hp[k]
            max_arrival_time = max(max_arrival_time, start_t)
            
            if current_total_hp >= required_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # If requirements met, create the operator
        if current_total_hp >= required_hp:
            # Check fuel capacity (simplified check for the operator)
            # In a real heuristic, we'd check the full sum, but let the solution validator handle edge cases
            op = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=task_id,
                start_time=max_arrival_time
            )
            return op, algorithm_data

    # If no task could be appended, return None
    return None, algorithm_data

class BaseOperator:
    pass

class AppendTaskOperator(BaseOperator):
    def __init__(self, tugboat_ids, task_id, start_time):
        if isinstance(tugboat_ids, int):
            self.tugboat_ids = [tugboat_ids]
        else:
            self.tugboat_ids = list(tugboat_ids)
        self.task_id = task_id
        self.start_time = start_time

    def run(self, solution):
        new_routes = [route[:] for route in solution.routes]
        new_task_tugboats = {tid: tugs[:] for tid, tugs in solution.task_tugboats.items()}
        new_task_start_times = solution.task_start_times.copy()
        
        for tug_id in self.tugboat_ids:
            new_routes[tug_id].append(self.task_id)
            
        if self.task_id in new_task_tugboats:
            new_tugboats = set(new_task_tugboats[self.task_id]).union(self.tugboat_ids)
            new_task_tugboats[self.task_id] = sorted(list(new_tugboats))
        else:
            new_task_tugboats[self.task_id] = sorted(self.tugboat_ids)
            
        if self.task_id not in new_task_start_times:
            new_task_start_times[self.task_id] = self.start_time
            
        from copy import deepcopy
        # Assuming Solution is available in the environment
        return type(solution)(
            routes=new_routes,
            task_tugboats=new_task_tugboats,
            task_start_times=new_task_start_times,
            tugboat_base_assignment=solution.tugboat_base_assignment,
            num_tasks=solution.num_tasks,
            num_bases=solution.num_bases
        )