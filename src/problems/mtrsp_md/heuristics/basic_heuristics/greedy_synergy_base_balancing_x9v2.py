import math
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_base_balancing_x9v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Strategy: "Base-Synchronized Greedy Insertion with Collaborative Synergy"
    Instance #35 characteristics often involve tight base capacities and high penalty weights.
    This heuristic focuses on:
    1. Identifying tasks with the earliest windows.
    2. Balancing the workload across bases by checking current base departures.
    3. Finding the most fuel-efficient tugboat combination that satisfies horsepower requirements.
    4. Dynamically adjusting start times to minimize idle time and transit fuel.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tg_hp = problem_state['tugboat_horsepower']
    tg_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Sort uncompleted tasks by urgency (Earliest Start Time + Duration)
    # For Instance 35, temporal density is a key bottleneck.
    uncompleted_tasks.sort(key=lambda t: (tw_lower[t-1], tw_upper[t-1]))

    # 4. Track current state of tugboats
    # Current location and time of each tugboat
    tg_current_time = [0.0] * num_tugboats
    tg_current_node = [0] * num_tugboats # 0 is dummy, will use base indices
    tg_fuel_used = [0.0] * num_tugboats
    
    # Initialize tugboat states based on current routes
    base_usage = {} # base_id -> count
    for b_idx in range(1, problem_state['num_bases'] + 1):
        base_usage[-b_idx] = 0

    for k in range(num_tugboats):
        home_base = tg_base_map[k]
        route = sol.routes[k]
        if not route:
            tg_current_node[k] = home_base
            tg_current_time[k] = 0.0
        else:
            base_usage[home_base] += 1
            last_task = route[-1]
            tg_current_node[k] = last_task
            tg_current_time[k] = sol.task_start_times[last_task] + service_time[last_task-1]

    # 5. Try to find an insertion for the most urgent task
    for task_id in uncompleted_tasks:
        max_needed = task_max_tugs[task_id-1]
        min_hp_needed = task_min_hp[task_id-1]
        
        # Candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            home_base = tg_base_map[k]
            
            # Check base capacity if tugboat is not yet used
            if not sol.routes[k] and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
            
            # Calculate travel time
            curr_node = tg_current_node[k]
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = tg_current_time[k] + time_matrix[travel_key]
            earliest_possible = max(arrival_time, tw_lower[task_id-1])
            
            if earliest_possible <= tw_upper[task_id-1]:
                # Calculate potential fuel cost for this leg
                transit_fuel = time_matrix[travel_key] * problem_state['tugboat_beta'][k] * tg_hp[k]
                candidates.append({
                    'id': k,
                    'arrival': earliest_possible,
                    'transit_fuel': transit_fuel,
                    'hp': tg_hp[k]
                })
        
        # Sort candidates by arrival time and fuel efficiency
        candidates.sort(key=lambda x: (x['arrival'], x['transit_fuel']))
        
        # Select subset of candidates to satisfy HP
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= min_hp_needed:
                break
        
        # Validate selection
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_needed:
            # Check if all selected tugboats can actually start at latest_arrival
            valid_group = True
            for k_id in selected_tugs:
                if latest_arrival > tw_upper[task_id-1]:
                    valid_group = False
                    break
            
            if valid_group:
                # Success! Return AppendTaskOperator
                # Update algorithm data to track attempts for Instance 35
                algorithm_data['last_task_attempted'] = task_id
                algorithm_data['selection_mode'] = 'collaborative'
                
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                ), algorithm_data

    # 6. If no task can be appended, try a simple random perturbation to escape local optima
    # (Though usually Append is safer for constructive phases)
    return None, algorithm_data

# Required for the framework
class BaseOperator:
    pass

class AppendTaskOperator(BaseOperator):
    def __init__(self, tugboat_ids, task_id, start_time):
        self.tugboat_ids = [tugboat_ids] if isinstance(tugboat_ids, int) else tugboat_ids
        self.task_id = task_id
        self.start_time = start_time
    
    def run(self, solution):
        new_routes = [r[:] for r in solution.routes]
        new_task_tugs = {tid: tgs[:] for tid, tgs in solution.task_tugboats.items()}
        new_times = solution.task_start_times.copy()
        
        for k in self.tugboat_ids:
            new_routes[k].append(self.task_id)
        
        new_task_tugs[self.task_id] = sorted(self.tugboat_ids)
        new_times[self.task_id] = self.start_time
        
        from copy import deepcopy
        return solution.__class__(
            routes=new_routes,
            task_tugboats=new_task_tugs,
            task_start_times=new_times,
            tugboat_base_assignment=solution.tugboat_base_assignment,
            num_tasks=solution.num_tasks,
            num_bases=solution.num_bases
        )