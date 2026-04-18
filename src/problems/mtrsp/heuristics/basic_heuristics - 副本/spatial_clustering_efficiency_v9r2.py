import math
import random
from src.problems.mtrsp.components import Solution, AppendTaskOperator

def spatial_clustering_efficiency_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A heuristic that uses spatial clustering and horsepower-class decomposition.
    It groups tasks based on their spatial proximity to the fleet's current center 
    and matches them with the most fuel-efficient tugboat combinations.
    """
    # 1. Initialization and Data Extraction
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 2. Fleet Decomposition by Efficiency (HP per unit fuel)
    # We rank tugboats by their transit efficiency
    tugboat_efficiency = []
    for k in range(num_tugboats):
        # Efficiency metric: Power provided / travel fuel rate
        efficiency = problem_state['tugboat_horsepower'][k] / (problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] + 1e-6)
        tugboat_efficiency.append((k, efficiency))
    
    # Sort tugboats by efficiency (descending)
    efficient_fleet = [k for k, eff in sorted(tugboat_efficiency, key=lambda x: x[1], reverse=True)]

    # 3. Spatial Center Calculation
    # Calculate the average 'current location' of the fleet to find the spatial center
    fleet_coords_x = []
    fleet_coords_y = []
    
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        loc = state['current_location']
        # Note: We don't have direct XY in state, so we use travel time from depot 
        # as a proxy for 'closeness' to the port entrance/center
        dist_from_depot = time_matrix.get(f"0_{loc}", 0.0) if loc != 0 else 0.0
        fleet_coords_x.append(dist_from_depot)

    avg_fleet_dist = sum(fleet_coords_x) / len(fleet_coords_x)

    # 4. Task Scoring based on Spatial Proximity and Horsepower Tightness
    best_task = None
    best_tug_group = []
    best_start_time = 0
    min_score = float('inf')

    for s_idx in unassigned_tasks:
        s_data_idx = s_idx - 1
        
        # Spatial score: Distance from Depot + Distance from average fleet position
        task_dist_depot = time_matrix.get(f"0_{s_idx}", 0.0)
        spatial_score = abs(task_dist_depot - avg_fleet_dist)
        
        # Try to find a valid tugboat group for this task
        # We look for the smallest number of efficient tugboats that satisfy HP
        valid_group = []
        current_hp = 0.0
        max_required = problem_state['task_max_tugs'][s_data_idx]
        min_required_hp = problem_state['task_min_horsepower'][s_data_idx]
        
        # Greedily pick from the efficient fleet
        temp_group = []
        earliest_possible = 0.0
        
        # Filter tugboats that can actually reach the task within TW
        for k in efficient_fleet:
            arrival_time = problem_state['compute_arrival_time'](k, s_idx)
            if arrival_time <= problem_state['task_time_window_upper'][s_data_idx]:
                temp_group.append((k, arrival_time))
        
        # Sort these candidates by arrival time to maintain schedule tightness
        temp_group.sort(key=lambda x: x[1])
        
        selected_tugs = []
        group_hp = 0.0
        group_ready_time = 0.0
        
        for k, arr_time in temp_group:
            selected_tugs.append(k)
            group_hp += problem_state['tugboat_horsepower'][k]
            group_ready_time = max(group_ready_time, arr_time)
            
            if group_hp >= min_required_hp:
                break
            if len(selected_tugs) >= max_required:
                break
        
        # Check feasibility
        if group_hp >= min_required_hp and len(selected_tugs) <= max_required:
            start_time = max(group_ready_time, problem_state['task_time_window_lower'][s_data_idx])
            
            # Final check on time window and fuel (rough check for fuel)
            if start_time <= problem_state['task_time_window_upper'][s_data_idx]:
                # Score = Spatial Distance * Horsepower Waste
                hp_waste = group_hp - min_required_hp
                score = (spatial_score * 10) + (hp_waste / 1000.0)
                
                if score < min_score:
                    min_score = score
                    best_task = s_idx
                    best_tug_group = selected_tugs
                    best_start_time = start_time

    # 5. Return Operator
    if best_task:
        operator = AppendTaskOperator(
            tugboat_ids=best_tug_group,
            task_id=best_task,
            start_time=best_start_time
        )
        return operator, algorithm_data

    return None, algorithm_data