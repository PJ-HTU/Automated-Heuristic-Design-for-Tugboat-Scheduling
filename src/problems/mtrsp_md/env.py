import json
import numpy as np
from src.problems.base.env import BaseEnv
from src.problems.mtrsp_md.components import Solution


class Env(BaseEnv):
    """MTRSP-MB environment for multi-base model with origin return constraint."""
    
    def __init__(self, data_name: str, **kwargs):
        """Initialize MTRSP-MB environment.
        
        Args:
            data_name: Name/path of the data file
            **kwargs: Additional arguments passed to BaseEnv
        """
        super().__init__(data_name, "mtrsp_md")
        
        # Maximum steps to construct a complete solution
        self.construction_steps = self.instance_data["num_tasks"]
        
        # Key item for solution comparison - total cost (fuel + penalty)
        self.key_item = "total_cost"
        
        # Comparison function: lower cost is better
        self.compare = lambda x, y: y - x
    
    @property
    def is_complete_solution(self) -> bool:
        return True
    
    def load_data(self, data_path: str) -> dict:
        """Load multi-base tugboat scheduling instance data from JSON file."""
        import json
        
        with open(data_path, 'r') as f:
            instance = json.load(f)
        
        tasks = instance['tasks']
        tugboats = instance['tugboats']
        bases = instance['bases']
        
        num_tasks = len(tasks)
        num_tugboats = len(tugboats)
        num_bases = len(bases)
        
        # Extract base capacity (按基地编号顺序：-1, -2, -3, ...)
        base_capacity = []
        for b in range(1, num_bases + 1):
            base_key = str(-b)
            base_capacity.append(bases[base_key]['capacity_out'])
        
        # Extract tugboat base assignment
        tugboat_base_assignment = []
        for k in range(1, num_tugboats + 1):
            tugboat_base_assignment.append(tugboats[str(k)]['home_base'])
        
        return {
            "num_tasks": num_tasks,
            "num_tugboats": num_tugboats,
            "num_bases": num_bases,
            "task_max_tugs": [tasks[str(s)]['num_tugs_needed'] for s in range(1, num_tasks+1)],
            "task_min_horsepower": [tasks[str(s)]['min_horsepower'] for s in range(1, num_tasks+1)],
            "task_time_window_lower": [tasks[str(s)]['time_window'][0] for s in range(1, num_tasks+1)],
            "task_time_window_upper": [tasks[str(s)]['time_window'][1] for s in range(1, num_tasks+1)],
            "task_service_time": [tasks[str(s)]['service_time'] for s in range(1, num_tasks+1)],
            "tugboat_horsepower": [tugboats[str(k)]['horsepower'] for k in range(1, num_tugboats+1)],
            "tugboat_fuel_capacity": [tugboats[str(k)]['fuel_capacity'] for k in range(1, num_tugboats+1)],
            "tugboat_alpha": [tugboats[str(k)]['alpha'] for k in range(1, num_tugboats+1)],
            "tugboat_beta": [tugboats[str(k)]['beta'] for k in range(1, num_tugboats+1)],
            "tugboat_base_assignment": tugboat_base_assignment,
            "base_capacity": base_capacity,
            "time_matrix": instance['time_matrix'],
            "big_M": instance['metadata']['M'],
            "planning_horizon": instance['metadata']['T_max'],
            "penalty_weight": instance['metadata']['W']
        }
    
    def init_solution(self) -> Solution:
        """Initialize an empty solution with no tasks assigned.
        
        Returns:
            Solution with empty routes, no task assignments, and no start times
        """
        num_tugboats = self.instance_data["num_tugboats"]
        num_tasks = self.instance_data["num_tasks"]
        num_bases = self.instance_data["num_bases"]
        tugboat_base_assignment = self.instance_data["tugboat_base_assignment"]
        
        # Create empty routes for each tugboat
        empty_routes = [[] for _ in range(num_tugboats)]
        
        # Create empty task tugboats dictionary
        empty_task_tugboats = {}
        
        # Create empty task start times dictionary
        empty_task_start_times = {}
        
        return Solution(
            routes=empty_routes, 
            task_tugboats=empty_task_tugboats,
            task_start_times=empty_task_start_times,
            tugboat_base_assignment=tugboat_base_assignment,
            num_tasks=num_tasks,
            num_bases=num_bases
        )
    
    def get_key_value(self, solution = None) -> float:
        """Calculate the objective function value for multi-base model.
        
        Objective = Service Fuel + Transit Fuel + penalty_weight x Number of Unexecuted Tasks
        
        Transit Fuel includes:
        - Z_out: From base origins to first tasks
        - Z_mid: Between tasks
        - Z_in: From last tasks to base destinations
        
        Args:
            solution: Solution to evaluate. If None, uses current_solution.
            
        Returns:
            Total cost (fuel + penalty)
        """
        if solution is None:
            solution = self.current_solution
        
        # Get instance data
        num_tasks = self.instance_data["num_tasks"]
        num_bases = self.instance_data["num_bases"]
        time_matrix = self.instance_data["time_matrix"]
        task_service_time = self.instance_data["task_service_time"]
        tugboat_horsepower = self.instance_data["tugboat_horsepower"]
        tugboat_alpha = self.instance_data["tugboat_alpha"]
        tugboat_beta = self.instance_data["tugboat_beta"]
        tugboat_base_assignment = self.instance_data["tugboat_base_assignment"]
        penalty_weight = self.instance_data["penalty_weight"]
        
        # Track executed tasks
        executed_tasks = set()
        for route in solution.routes:
            task_nodes = [node for node in route if 1 <= node <= num_tasks]
            executed_tasks.update(task_nodes)
        
        # ========== Service Fuel Consumption ==========
        service_fuel = 0.0
        for task_id, tugboat_ids in solution.task_tugboats.items():
            T_s = task_service_time[task_id - 1]  # Convert to 0-indexed
            
            # Service fuel for each tugboat
            for tugboat_id in tugboat_ids:
                α_k = tugboat_alpha[tugboat_id]
                HP_k = tugboat_horsepower[tugboat_id]
                
                # Z_service = α_k × HP_k × T_s
                service_fuel += α_k * HP_k * T_s
        
        # ========== Transit Fuel Consumption ==========
        transit_fuel = 0.0
        
        for tugboat_id, route in enumerate(solution.routes):
            if len(route) == 0:
                continue
            
            # ⭐ 关键修改：过滤出任务节点（排除基地和终点）
            task_route = [node for node in route if 1 <= node <= num_tasks]
            
            if len(task_route) == 0:
                continue
            
            HP_k = tugboat_horsepower[tugboat_id]
            β_k = tugboat_beta[tugboat_id]
            home_base = tugboat_base_assignment[tugboat_id]  # Negative integer: -1, -2, -3, ...
            
            # Z_out: From base origin to first task
            first_task = task_route[0]
            key_out = f"{home_base}_{first_task}"
            if key_out in time_matrix:
                t_out = time_matrix[key_out]
                transit_fuel += β_k * HP_k * t_out
            
            # Z_mid: Between tasks
            for i in range(len(task_route) - 1):
                from_task = task_route[i]
                to_task = task_route[i + 1]
                key_mid = f"{from_task}_{to_task}"
                if key_mid in time_matrix:
                    t_mid = time_matrix[key_mid]
                    transit_fuel += β_k * HP_k * t_mid
            
            # Z_in: From last task to base destination
            last_task = task_route[-1]
            dest_node = num_tasks - home_base  # Destination: n - b (e.g., n - (-1) = n + 1)
            key_in = f"{last_task}_{dest_node}"
            if key_in in time_matrix:
                t_in = time_matrix[key_in]
                transit_fuel += β_k * HP_k * t_in
        
        # ========== Penalty for Unexecuted Tasks ==========
        num_unexecuted = num_tasks - len(executed_tasks)
        penalty = penalty_weight * num_unexecuted
        
        # ========== Total Cost ==========
        total_cost = service_fuel + transit_fuel + penalty
        
        return total_cost
    
    def validation_solution(self, solution = None) -> bool:
        """Validate solution feasibility for multi-base model.
        
        Based on Model 1's correct validation logic, adapted for multi-base constraints.
        
        Checks:
        1. Task node validity
        2. Task execution constraints (tugboat count, horsepower)
        3. Start times and time windows
        4. Base capacity constraints
        5. Tugboat constraints (time feasibility, fuel capacity)
        6. Origin return constraints
        
        Args:
            solution: Solution to validate. If None, uses current_solution.
            
        Returns:
            True if solution is feasible, False otherwise
        """
        if solution is None:
            solution = self.current_solution
        
        # Get instance data
        num_tasks = self.instance_data["num_tasks"]
        num_tugboats = self.instance_data["num_tugboats"]
        num_bases = self.instance_data["num_bases"]
        task_max_tugs = self.instance_data["task_max_tugs"]
        task_time_window_lower = self.instance_data["task_time_window_lower"]
        task_time_window_upper = self.instance_data["task_time_window_upper"]
        task_min_horsepower = self.instance_data["task_min_horsepower"]
        task_service_time = self.instance_data["task_service_time"]
        tugboat_horsepower = self.instance_data["tugboat_horsepower"]
        tugboat_fuel_capacity = self.instance_data["tugboat_fuel_capacity"]
        tugboat_alpha = self.instance_data["tugboat_alpha"]
        tugboat_beta = self.instance_data["tugboat_beta"]
        tugboat_base_assignment = self.instance_data["tugboat_base_assignment"]
        base_capacity = self.instance_data["base_capacity"]
        time_matrix = self.instance_data["time_matrix"]
        planning_horizon = self.instance_data["planning_horizon"]
        
        # ========== 1. Check Task Node Validity ==========
        for route in solution.routes:
            for task_id in route:
                if not (1 <= task_id <= num_tasks):
                    return False
        
        # Identify executed tasks
        executed_tasks = set()
        for route in solution.routes:
            executed_tasks.update(route)
        
        # Build task assignments: task_id -> list of tugboat_ids
        # Using solution.task_tugboats if available, otherwise build from routes
        if hasattr(solution, 'task_tugboats') and solution.task_tugboats:
            task_assignments = solution.task_tugboats
        else:
            task_assignments = {}
            for task_id in executed_tasks:
                task_assignments[task_id] = []
                for tugboat_id, route in enumerate(solution.routes):
                    if task_id in route:
                        task_assignments[task_id].append(tugboat_id)
        
        # ========== 2. Check Task Execution Constraints ==========
        for task_id in executed_tasks:
            tugboats_assigned = task_assignments[task_id]
            
            # Check: at most task_max_tugs tugboats
            if len(tugboats_assigned) > task_max_tugs[task_id - 1]:
                return False
            
            # Check: total horsepower >= task_min_horsepower
            total_hp = sum(tugboat_horsepower[tug_id] for tug_id in tugboats_assigned)
            if total_hp < task_min_horsepower[task_id - 1]:
                return False
        
        # ========== 3. Validate Start Times ==========
        start_times = solution.task_start_times
        
        # Check all executed tasks have start times
        for task_id in executed_tasks:
            if task_id not in start_times:
                return False
            
            task_start = start_times[task_id]
            
            # Check: service starts within time window
            if task_start < task_time_window_lower[task_id - 1] or \
               task_start > task_time_window_upper[task_id - 1]:
                return False
            
            # Check: service finishes within planning horizon
            finish_time = task_start + task_service_time[task_id - 1]
            if finish_time > planning_horizon:
                return False
        
        # ========== 4. Check Base Capacity Constraints ==========
        # Count tugboats departing from and returning to each base
        base_departures = {b: 0 for b in range(1, num_bases + 1)}
        base_arrivals = {b: 0 for b in range(1, num_bases + 1)}
        
        for tugboat_id, route in enumerate(solution.routes):
            if len(route) == 0:
                continue
            
            home_base = tugboat_base_assignment[tugboat_id]  # Negative: -1, -2, -3, ...
            base_idx = -home_base  # Convert to positive: 1, 2, 3, ...
            
            base_departures[base_idx] += 1
            base_arrivals[base_idx] += 1
        
        # Check capacity constraints
        for b in range(1, num_bases + 1):
            capacity = base_capacity[b - 1]  # 0-indexed
            
            if base_departures[b] > capacity:
                return False
            
            if base_arrivals[b] > capacity:
                return False
        
        # ========== 5. Check Tugboat Constraints ==========
        for tugboat_id, route in enumerate(solution.routes):
            if len(route) == 0:
                continue
            
            tugboat_hp = tugboat_horsepower[tugboat_id]
            alpha = tugboat_alpha[tugboat_id]
            beta = tugboat_beta[tugboat_id]
            home_base = tugboat_base_assignment[tugboat_id]  # Negative: -1, -2, -3, ...
            
            # Check time feasibility: tugboat can arrive before each task starts
            current_time = 0.0
            current_node = home_base  # Start from home base (negative number)
            
            for task_id in route:
                # Get travel time from current position to task
                key = f"{current_node}_{task_id}"
                if key not in time_matrix:
                    return False
                
                travel_time = time_matrix[key]
                arrival_time = current_time + travel_time
                task_start = start_times[task_id]
                
                # Tugboat must arrive before or at task start time
                if arrival_time > task_start:
                    return False
                
                # Update time to end of service
                current_time = task_start + task_service_time[task_id - 1]
                current_node = task_id
            
            # Check return to base is possible within planning horizon
            dest_node = num_tasks - home_base  # Destination: n - b
            key_return = f"{current_node}_{dest_node}"
            
            if key_return not in time_matrix:
                return False
            
            return_time = time_matrix[key_return]
            final_time = current_time + return_time
            
            if final_time > planning_horizon:
                return False
            
            # Check fuel capacity
            total_fuel = 0.0
            current_node = home_base
            
            for task_id in route:
                # Travel fuel
                key = f"{current_node}_{task_id}"
                travel_time = time_matrix[key]
                travel_fuel = beta * tugboat_hp * travel_time
                total_fuel += travel_fuel
                
                # Service fuel
                service_fuel = alpha * tugboat_hp * task_service_time[task_id - 1]
                total_fuel += service_fuel
                
                current_node = task_id
            
            # Return to depot fuel
            dest_node = num_tasks - home_base
            key_return = f"{current_node}_{dest_node}"
            return_travel_time = time_matrix[key_return]
            return_fuel = beta * tugboat_hp * return_travel_time
            total_fuel += return_fuel
            
            # Check capacity constraint
            if total_fuel > tugboat_fuel_capacity[tugboat_id]:
                return False
        
        # ========== 6. Check Origin Return Constraint ==========
        # Verify tugboat_base_assignment matches solution structure
        if hasattr(solution, 'tugboat_base_assignment'):
            for tugboat_id in range(num_tugboats):
                expected_base = tugboat_base_assignment[tugboat_id]
                actual_base = solution.tugboat_base_assignment[tugboat_id]
                
                if expected_base != actual_base:
                    return False
        
        return True


    def helper_function(self) -> dict:
        """Return dictionary of all helper functions for heuristic algorithms.
        
        Includes helper functions specific to multi-base model.
        """
        return {
            # Core functions from env
            "get_problem_state": self.get_problem_state,
            "validation_solution": self.validation_solution,
        }