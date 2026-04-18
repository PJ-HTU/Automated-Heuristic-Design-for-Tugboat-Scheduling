import random
from typing import Tuple, List, Dict, Union, Optional
from src.problems.mtrsp.components import Solution, InsertTaskOperator, BaseOperator

class RemoveTaskOperator(BaseOperator):
    """
    Custom operator to remove a task from all routes it belongs to.
    This is necessary for 'Ruin' strategies in LNS.
    """
    def __init__(self, task_id: int):
        self.task_id = task_id

    def run(self, solution: Solution) -> Solution:
        new_routes = []
        for route in solution.routes:
            new_routes.append([t for t in route if t != self.task_id])
        
        new_task_tugboats = {tid: tgs[:] for tid, tgs in solution.task_tugboats.items() if tid != self.task_id}
        new_task_start_times = {tid: time for tid, time in solution.task_start_times.items() if tid != self.task_id}
        
        return Solution(
            routes=new_routes,
            task_tugboats=new_task_tugboats,
            task_start_times=new_task_start_times,
            num_tasks=solution.num_tasks
        )

def ruin_worst_fuel_removal_v8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> Tuple[Optional[BaseOperator], dict]:
    """
    Ruin strategy: Identifies and removes the 'worst' task in terms of fuel efficiency.
    Efficiency is calculated as the additional transit fuel required to include the task.
    """
    solution = problem_state['current_solution']
    task_tugboats = solution.task_tugboats
    
    if not task_tugboats:
        unassigned = problem_state['get_unassigned_tasks']()
        if not unassigned:
            return None, algorithm_data
        target_task = random.choice(unassigned)
        return InsertTaskOperator(0, target_task, 0, problem_state['task_time_window_lower'][target_task-1]), algorithm_data

    task_waste = {}
    
    for task_id, assigned_tugs in task_tugboats.items():
        waste_score = 0.0
        for tug_id in assigned_tugs:
            if tug_id >= len(solution.routes):
                continue
                
            route = solution.routes[tug_id]
            if task_id not in route:
                continue
                
            idx = route.index(task_id)
            
            hp = problem_state['tugboat_horsepower'][tug_id]
            beta = problem_state['tugboat_beta'][tug_id]
            
            prev_node = route[idx-1] if idx > 0 else 0
            key_in = f"{prev_node}_{task_id}"
            t_in = problem_state['time_matrix'].get(key_in, 0.0)
            
            next_node = route[idx+1] if idx < len(route) - 1 else 0
            key_out = f"{task_id}_{next_node}"
            t_out = problem_state['time_matrix'].get(key_out, 0.0)
            
            waste_score += (t_in + t_out) * hp * beta
            
        task_waste[task_id] = waste_score

    if not task_waste:
        return None, algorithm_data

    sorted_tasks = sorted(task_waste.items(), key=lambda x: x[1], reverse=True)
    
    target_task_id = sorted_tasks[0][0]
    
    operator = RemoveTaskOperator(target_task_id)
    
    ruin_count = algorithm_data.get('ruin_history_count', 0)
    algorithm_data['ruin_history_count'] = ruin_count + 1
    algorithm_data['last_removed_task'] = target_task_id

    return operator, algorithm_data