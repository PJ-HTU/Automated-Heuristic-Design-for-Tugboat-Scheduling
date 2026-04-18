from src.problems.mtrsp.components import *
import math

def bottleneck_aware_synergy_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Bottleneck-Aware Heuristic.
    
    This heuristic identifies tasks that are 'bottlenecks' by analyzing the 
    intersection of spatial demand and temporal urgency. It uses an opportunity 
    cost model to assign tugboats, ensuring high-HP vessels are preserved for 
    demanding tasks unless they are the only ones available to meet a deadline.
    """
    
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract Instance Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Initialize algorithm data for tracking state across calls
    if 'assigned_count' not in algorithm_data:
        algorithm_data['assigned_count'] = 0
    
    # 1. Calculate Spatial Demand (Density of tasks in certain time windows)
    # This identifies "busy" periods where tugboats are most needed
    time_bins = [0] * 25 # 24 hour horizon
    for tid in unassigned_tasks:
        idx = tid - 1
        start_bin = int(max(0, min(24, task_tw_lower[idx])))
        end_bin = int(max(0, min(24, task_tw_upper[idx])))
        for b in range(start_bin, end_bin + 1):
            time_bins[b] += 1

    # 2. Evaluate Tugboat States and Opportunity Costs
    tugboat_states = []
    avg_hp = sum(tugboat_hp) / num_tugboats
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tugboat_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tugboat_hp[k],
            'opp_cost': tugboat_hp[k] / avg_hp # Higher HP = higher cost to "waste" on small tasks
        })

    # 3. Task Prioritization Logic
    task_candidates = []
    for tid in unassigned_tasks:
        idx = tid - 1
        # Slack relative to duration
        slack = task_tw_upper[idx] - task_tw_lower[idx]
        # Urgency relative to current simulation time
        earliest_possible_start = min(s['time'] for s in tugboat_states)
        time_to_deadline = task_tw_upper[idx] - earliest_possible_start
        
        # Bottleneck factor: Is this task in a crowded time window?
        mid_time = (task_tw_lower[idx] + task_tw_upper[idx]) / 2
        density = time_bins[int(max(0, min(24, mid_time)))]
        
        # Priority Score: Lower is more urgent/important
        # Weighting: 40% Deadline, 30% Slack, 30% Density/Difficulty
        priority_score = (time_to_deadline * 0.4) + (slack * 0.3) - (density * 0.5) + (task_min_hp[idx] / avg_hp * 0.2)
        task_candidates.append((tid, priority_score))

    task_candidates.sort(key=lambda x: x[1])

    # 4. Search for Best-Matching Tugboat Group
    for tid, _ in task_candidates:
        idx = tid - 1
        req_hp = task_min_hp[idx]
        max_allowed = task_max_tugs[idx]
        
        viable_tugs = []
        for ts in tugboat_states:
            # Travel calculation
            move_key = f"{ts['loc']}_{tid}"
            if move_key not in time_matrix: continue
            
            t_travel = time_matrix[move_key]
            arrival_time = ts['time'] + t_travel
            start_time = max(arrival_time, task_tw_lower[idx])
            
            # Constraints
            if start_time > task_tw_upper[idx]: continue
            
            return_key = f"{tid}_{num_tasks + 1}"
            t_return = time_matrix.get(return_key, 0)
            if (start_time + task_service_time[idx] + t_return) > planning_horizon: continue
            
            # Fuel Check
            f_needed = (t_travel * tug_beta[ts['id']] + task_service_time[idx] * tug_alpha[ts['id']] + t_return * tug_beta[ts['id']]) * ts['hp']
            if f_needed > ts['fuel_rem']: continue
            
            viable_tugs.append({
                'id': ts['id'],
                'hp': ts['hp'],
                'start': start_time,
                'opp_cost': ts['opp_cost'],
                'travel': t_travel
            })
            
        if not viable_tugs:
            continue

        # Synergy selection: Minimize (Waste HP + Opportunity Cost + Arrival Delay)
        # We look for the group that satisfies HP with minimum "future impact"
        best_group = None
        min_impact = float('inf')
        
        # Sort viable tugs by a mix of start time and HP efficiency
        viable_tugs.sort(key=lambda x: (x['start'], x['hp']))
        
        # Try to find a single tug first (Efficiency)
        for vt in viable_tugs:
            if vt['hp'] >= req_hp:
                impact = (vt['hp'] - req_hp) * 0.5 + vt['opp_cost'] * 2.0 + (vt['start'] - task_tw_lower[idx])
                if impact < min_impact:
                    min_impact = impact
                    best_group = [vt]
        
        # If no single tug or if collaborative might be better, try combinations
        if max_allowed > 1:
            # Sort by HP descending for collaboration to meet high requirements
            viable_tugs.sort(key=lambda x: x['hp'], reverse=True)
            current_group = []
            current_hp = 0
            for vt in viable_tugs:
                current_group.append(vt)
                current_hp += vt['hp']
                if current_hp >= req_hp:
                    if len(current_group) <= max_allowed:
                        sync_start = max(g['start'] for g in current_group)
                        if sync_start <= task_tw_upper[idx]:
                            # Calculate collaborative impact
                            total_opp = sum(g['opp_cost'] for g in current_group)
                            impact = (current_hp - req_hp) * 0.3 + total_opp * 1.5 + (sync_start - task_tw_lower[idx])
                            if impact < min_impact:
                                min_impact = impact
                                best_group = list(current_group)
                    break

        if best_group:
            actual_start = max(g['start'] for g in best_group)
            algorithm_data['assigned_count'] += 1
            return AppendTaskOperator(
                tugboat_ids=[g['id'] for g in best_group],
                task_id=tid,
                start_time=actual_start
            ), algorithm_data

    return None, algorithm_data