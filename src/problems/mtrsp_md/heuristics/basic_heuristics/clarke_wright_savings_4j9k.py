import math
import random

def clarke_wright_savings_4j9k(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    hp = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    
    current_sol = problem_state['current_solution']
    
    if 'initialized' not in algorithm_data:
        algorithm_data['initialized'] = True
        algorithm_data['tried_pairs'] = set()

    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    savings = []
    
    for i in range(1, num_tasks + 1):
        for j in range(1, num_tasks + 1):
            if i == j or (i, j) in algorithm_data['tried_pairs']:
                continue
            
            for k in range(num_tugboats):
                base_id = tug_base_map[k]
                dest_node = num_tasks + abs(base_id)
                
                key_base_i = f"{base_id}_{i}"
                key_i_j = f"{i}_{j}"
                key_j_base = f"{j}_{dest_node}"
                
                if key_base_i in time_matrix and key_i_j in time_matrix and key_j_base in time_matrix:
                    key_base_j = f"{base_id}_{j}"
                    key_i_base = f"{i}_{dest_node}"
                    
                    if key_base_j in time_matrix and key_i_base in time_matrix:
                        s_val = time_matrix[key_i_base] + time_matrix[key_base_j] - time_matrix[key_i_j]
                        if s_val > 0:
                            savings.append((s_val, i, j, k))

    savings.sort(key=lambda x: x[0], reverse=True)

    for s_val, i, j, k in savings:
        algorithm_data['tried_pairs'].add((i, j))
        
    return None, algorithm_data