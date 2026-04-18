from src.problems.mtrsp_md.components import *
import math

def adaptive_synergy_resource_pressure_v4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Synergy and Resource Pressure (ASRP) Heuristic.
    
    Synthesizes bottleneck detection with spatial efficiency and resource preservation.
    Focuses on identifying tasks that exert high pressure on available horsepower
    and building coalitions that maximize horsepower-per-fuel-unit.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Analyze Current Fleet State and Base Loads
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Tasks based on Resource Pressure and Synergy
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Spatial Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check (Origin Return constraint)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            travel_fuel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            service_fuel = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            return_fuel = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + travel_fuel + service_fuel + return_fuel > tug['fuel_cap']:
                continue
            
            if early_start + task_durations[t_idx] + time_matrix[ret_key] > horizon:
                continue

            feasible_tugs.append({
                'id': k, 'arr': arr_time, 'hp': tug['hp'], 
                'fuel_cost': travel_fuel + service_fuel,
                'travel_time': time_matrix[travel_key],
                'b_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # Resource Pressure Index (RPI): HP required vs total feasible HP
        total_feasible_hp = sum(ft['hp'] for ft in feasible_tugs)
        if total_feasible_hp < task_hp_req[t_idx]: continue
        rpi = task_hp_req[t_idx] / (total_feasible_hp + 1e-6)

        # Build Optimized Coalition: Greedy HP/Fuel efficiency
        # Sort by (Arrival Time, Fuel Efficiency)
        feasible_tugs.sort(key=lambda x: (x['arr'], x['fuel_cost'] / (x['hp'] + 1e-6)))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        actual_start = max(max_arr, task_tw_lower[t_idx])
        
        # 5. Multi-Criteria Scoring
        # A: Pressure Score (Higher is more urgent)
        pressure_score = 15.0 * rpi
        
        # B: Urgency Score (Proximity to deadline)
        urgency = 1.0 - (task_tw_upper[t_idx] - actual_start) / horizon
        urgency_score = 8.0 * urgency
        
        # C: Efficiency Score (Fuel per HP provided)
        total_fuel = sum(st['fuel_cost'] for st in selected_tugs)
        efficiency_score = 5.0 * (current_hp / (total_fuel + 1.0))
        
        # D: Base Balance Penalty
        balance_penalty = 0.0
        for st in selected_tugs:
            if not routes[st['id']]:
                load_factor = base_usage[st['b_id']] / base_caps[abs(st['b_id'])-1]
                balance_penalty += 4.0 * (load_factor ** 2)

        total_score = pressure_score + urgency_score + efficiency_score - balance_penalty
        
        task_candidates.append({
            'op': AppendTaskOperator([st['id'] for st in selected_tugs], tid, actual_start),
            'score': total_score
        })

    if not task_candidates:
        return None, {}

    # Pick the best scoring task
    best_candidate = max(task_candidates, key=lambda x: x['score'])
    return best_candidate['op'], {}