"""
Test script for ALNS solver on MTRSP.

Usage:
    python test_alns.py <instance_file>

Example:
    python test_alns.py ../instances/instance_10_5.json
"""

import sys
import os
import json
from pathlib import Path

# Add parent directories to path
current_dir = Path(__file__).resolve().parent
mtrsp_dir = current_dir.parent
problems_dir = mtrsp_dir.parent
src_dir = problems_dir.parent
mace_root = src_dir.parent

# Add both MACE root and src directory to path
sys.path.insert(0, str(mace_root))
sys.path.insert(0, str(src_dir))
sys.path.insert(0, str(mtrsp_dir))

# Try different import methods
try:
    from src.problems.mtrsp.env import Env
    from src.problems.mtrsp.heuristics.alns_solver import ALNSSolver
except ModuleNotFoundError:
    try:
        # Try direct import
        from env import Env
        from alns_solver import ALNSSolver
    except ModuleNotFoundError:
        # Import from absolute paths
        import importlib.util

        env_path = mtrsp_dir / "env.py"
        spec = importlib.util.spec_from_file_location("env", env_path)
        env_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(env_module)
        Env = env_module.Env

        alns_path = current_dir / "alns_solver.py"
        spec = importlib.util.spec_from_file_location("alns_solver", alns_path)
        alns_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(alns_module)
        ALNSSolver = alns_module.ALNSSolver


def main():
    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python test_alns.py <instance_file>")
        print("\nSearching for available instances...")

        # Find available instances
        instance_dir = Path(__file__).parent.parent / "instances"
        if instance_dir.exists():
            instances = sorted(instance_dir.glob("*.json"))
            if instances:
                print("\nAvailable instances:")
                for inst in instances[:10]:  # Show first 10
                    print(f"  {inst.name}")
                print("\nExample usage:")
                print(f"  python test_alns.py {instances[0]}")
            else:
                print("No instances found in", instance_dir)

        return

    instance_file = sys.argv[1]

    # Check if file exists
    if not os.path.exists(instance_file):
        print(f"Error: Instance file '{instance_file}' not found")
        return

    print("="*80)
    print("ALNS Solver for Multi-Tugboat Routing and Scheduling Problem (MTRSP)")
    print("="*80)
    print(f"Instance file: {instance_file}")
    print()

    # Load environment
    print("Loading instance...")
    env = Env(data_name=instance_file)

    # Print instance statistics
    print("\nInstance Statistics:")
    print(f"  Number of tasks: {env.instance_data['num_tasks']}")
    print(f"  Number of tugboats: {env.instance_data['num_tugboats']}")
    print(f"  Planning horizon: {env.instance_data['planning_horizon']} hours")
    print(f"  Penalty weight: {env.instance_data['penalty_weight']}")
    print()

    # Configure ALNS
    config = {
        'max_iterations': 5000,
        'destroy_ratio_min': 0.1,
        'destroy_ratio_max': 0.4,
        'initial_temp': 1000.0,
        'cooling_rate': 0.995,
        'sigma1': 33,
        'sigma2': 9,
        'sigma3': 3,
        'weight_update_freq': 100,
        'priority_weights': {
            'urgency': 0.4,
            'efficiency': 0.35,
            'complexity': 0.25
        },
        'seed': 42,
        'verbose': True
    }

    # Create solver
    solver = ALNSSolver(env, config)

    # Solve
    print("Starting optimization...")
    print()
    solution = solver.solve()

    # Validate and print solution
    print("\n" + "="*80)
    print("Solution Validation")
    print("="*80)

    is_valid = env.validation_solution(solution)
    print(f"Solution is valid: {is_valid}")

    if not is_valid:
        print("WARNING: Solution violates some constraints!")

    print()
    print("="*80)
    print("Solution Summary")
    print("="*80)

    num_completed = len(solution.task_tugboats)
    num_total = env.instance_data['num_tasks']
    completion_rate = 100 * num_completed / num_total

    print(f"Tasks completed: {num_completed}/{num_total} ({completion_rate:.1f}%)")
    print(f"Total objective: {solver.best_objective:.2f}")

    # Calculate fuel consumption
    executed_tasks = set()
    for route in solution.routes:
        executed_tasks.update(route)

    unexecuted = num_total - len(executed_tasks)
    penalty = env.instance_data['penalty_weight'] * unexecuted
    fuel_consumption = solver.best_objective - penalty

    print(f"Fuel consumption: {fuel_consumption:.2f} kg")
    print(f"Penalty for unexecuted tasks: {penalty:.2f}")
    print()

    # Print detailed solution
    print("="*80)
    print("Detailed Solution")
    print("="*80)
    print(solution)
    print()

    # Save solution to file
    output_file = instance_file.replace('.json', '_alns_solution.json')

    solution_dict = {
        'instance_file': instance_file,
        'algorithm': 'ALNS',
        'config': config,
        'objective': solver.best_objective,
        'fuel_consumption': fuel_consumption,
        'penalty': penalty,
        'tasks_completed': num_completed,
        'tasks_total': num_total,
        'completion_rate': completion_rate,
        'is_valid': is_valid,
        'routes': solution.routes,
        'task_tugboats': solution.task_tugboats,
        'task_start_times': solution.task_start_times,
        'statistics': {
            'iterations': solver.stats['iterations'],
            'best_iteration': solver.stats['best_iteration'],
            'accepted_solutions': solver.stats['accepted_solutions'],
            'acceptance_rate': solver.stats['accepted_solutions'] / solver.stats['iterations']
        }
    }

    with open(output_file, 'w') as f:
        json.dump(solution_dict, f, indent=2)

    print(f"Solution saved to: {output_file}")
    print()


if __name__ == "__main__":
    main()
