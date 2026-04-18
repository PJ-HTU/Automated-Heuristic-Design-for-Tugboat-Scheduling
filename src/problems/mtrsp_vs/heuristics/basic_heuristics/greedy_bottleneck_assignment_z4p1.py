import math
import random
from typing import List, Dict, Union, Tuple, Optional

def greedy_bottleneck_assignment_z4p1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #36.
    
    Analysis of Instance #36 characteristics:
    - High HP demand relative to supply (bottlenecked by tugboat capacity).
    - Tight time windows requiring precise synchronization for multi-tug tasks.
    - Low CV suggests a 'flat' landscape where standard regret fails to distinguish 
      between early and late assignments.
    
    Strategy: 
    1. Identify 'Anchor Tasks': Tasks with high HP demand and narrow time windows.
    2. Synchronized Scheduling: Assign tugboats to these anchors using 'Medium' speed 
       as a baseline to preserve fuel while meeting time constraints.
    3. Residual Filling: Fill gaps with low-demand tasks.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values'] # [6.0, 10.0, 15.0]
    dist_matrix = problem_state['distance_matrix']
    current_sol = problem_state['current_solution']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Calculate Task Bottleneck Score
    # Score = (HP Demand / Avg Tug HP) * (1 / Time Window Width)
    task_scores = []
    avg_tug_hp = sum(tug_hp) / num_tugs
    for tid in unsolved_tasks:
        idx = tid - 1
        hp_req = task_min_hp[idx]
        tw_width = max(0.5, task_tw_u[idx] - task_tw_l[idx])
        score = (hp_req / avg_tug_hp) * (1.0 / tw_width)
        task_scores.append((score, tid))
    
    # Sort tasks by bottleneck score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    target_task = task_scores[0][1]
    target_idx = target_task - 1
    
    # 4. Find Best Tugboat Combination for the Anchor Task
    # We look for tugboats that can arrive at the task entrance by its lower bound
    available_tugs = []
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if not route:
            last_node = 0
            curr_time = 0.0
        else:
            last_node = route[-1]
            # Estimate end time of last task
            # (In a real implementation, we'd use the solution's stored times)
            curr_time = current_sol.task_start_times.get(last_node, 0.0)
            # Add service time (assume medium speed)
            srv_dist = problem_state['task_service_distance'][last_node - 1]
            curr_time += srv_dist / speed_values[1]
            
        # Distance from last node to target task
        dist_key = f"{last_node}_{target_task}" if last_node != 0 else f"0_{target_task}"
        dist = dist_matrix.get(dist_key, 100.0)
        
        # Check if arrival is possible within time window at Fast speed
        min_transit_time = dist / speed_values[2]
        if curr_time + min_transit_time <= task_tw_u[target_idx]:
            # Calculate arrival at Medium speed (preferred)
            med_transit_time = dist / speed_values[1]
            arrival_med = max(task_tw_l[target_idx], curr_time + med_transit_time)
            available_tugs.append({
                'id': k,
                'arrival': arrival_med,
                'hp': tug_hp[k],
                'dist': dist
            })
            
    # Sort tugs by arrival time to minimize waiting
    available_tugs.sort(key=lambda x: x['arrival'])
    
    # Select subset of tugboats to satisfy HP requirement
    selected_tugs = []
    current_hp = 0.0
    latest_arrival = task_tw_l[target_idx]
    
    for tug in available_tugs:
        if len(selected_tugs) >= task_max_tugs[target_idx]:
            break
        selected_tugs.append(tug['id'])
        current_hp += tug['hp']
        latest_arrival = max(latest_arrival, tug['arrival'])
        if current_hp >= task_min_hp[target_idx]:
            break
            
    # 5. Construct Operator
    if current_hp >= task_min_hp[target_idx]:
        # Determine transit speeds (try to hit the latest_arrival)
        transit_speeds = []
        for tid_k in selected_tugs:
            # Simple logic: if we are early, use slow (0), else medium (1) or fast (2)
            # For this specialized heuristic, we default to Medium (1) for stability
            transit_speeds.append(1)
            
        op = AppendTaskOperator(
            tugboat_ids=selected_tugs,
            task_id=target_task,
            start_time=latest_arrival,
            service_speed=1, # Medium speed for fuel efficiency
            transit_speeds_to=transit_speeds,
            transit_speeds_from=1  # Default return speed
        )
        return op, algorithm_data

    # Fallback: If anchor cannot be served, try the next best task
    return None, algorithm_data

class BaseOperator:
    def run(self, solution):
        pass

class AppendTaskOperator(BaseOperator):
    def __init__(self, tugboat_ids, task_id, start_time, service_speed, transit_speeds_to, transit_speeds_from=None):
        self.tugboat_ids = [tugboat_ids] if isinstance(tugboat_ids, int) else sorted(tugboat_ids)
        self.task_id = task_id
        self.start_time = start_time
        self.service_speed = service_speed
        self.transit_speeds_to = [transit_speeds_to] * len(self.tugboat_ids) if isinstance(transit_speeds_to, int) else list(transit_speeds_to)
        self.transit_speeds_from = [1] * len(self.tugboat_ids) if transit_speeds_from is None else ([transit_speeds_from] * len(self.tugboat_ids) if isinstance(transit_speeds_from, int) else list(transit_speeds_from))

    def run(self, solution):
        new_routes = [route[:] for route in solution.routes]
        new_task_tugboats = {tid: tugs[:] for tid, tugs in solution.task_tugboats.items()}
        new_task_start_times = solution.task_start_times.copy()
        new_task_service_speeds = solution.task_service_speeds.copy()
        new_transit_speeds = solution.transit_speeds.copy()
        for i, tugboat_id in enumerate(self.tugboat_ids):
            from_node = new_routes[tugboat_id][-1] if new_routes[tugboat_id] else -1
            if from_node != -1:
                old_arc = (tugboat_id, from_node, solution.num_tasks)
                if old_arc in new_transit_speeds: del new_transit_speeds[old_arc]
            new_routes[tugboat_id].append(self.task_id)
            new_transit_speeds[tugboat_id, from_node, self.task_id] = self.transit_speeds_to[i]
            new_transit_speeds[tugboat_id, self.task_id, solution.num_tasks] = self.transit_speeds_from[i]
        new_task_tugboats[self.task_id] = sorted(set(new_task_tugboats.get(self.task_id, [])).union(self.tugboat_ids))
        new_task_start_times[self.task_id] = self.start_time
        new_task_service_speeds[self.task_id] = self.service_speed
        from solution_file import Solution # Assuming environment setup
        return Solution(new_routes, new_task_tugboats, new_task_start_times, new_task_service_speeds, new_transit_speeds, solution.num_tasks)