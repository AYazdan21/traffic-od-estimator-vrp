import networkx as nx
import numpy as np
import warnings
import time

warnings.filterwarnings('ignore')

from generator import DataGenerator
from estimator import ODEstimator
from vrp_solver import VRPSolver, calculate_demands

from typing import Any, Dict, List

def run_scenario(nodes: int = 15, origins: int = 4, dests: int = 4, noise: float = 1.0, reg: float = 0.5, reg_type: str = 'l1', run_vrp: bool = False, seed: int = 42) -> Dict[str, Any]:
    """
    Runs a single simulation scenario and returns the error metrics.
    """
    try:
        # 1. Generate Data
        gen = DataGenerator(num_nodes=nodes, edge_prob=0.3, num_origins=origins, num_destinations=dests, seed=seed)
        data = gen.generate_all(noise_std=noise)
        
        # 2. Estimate OD
        estimator = ODEstimator(data['P_matrix'], data['link_counts'], regularization_weight=reg, reg_type=reg_type)
        OD_est = estimator.estimate()
        metrics = estimator.evaluate(data['OD_true'])
        
        count_mae = metrics['Count_MAE']
        od_error = metrics['OD_Relative_Error'] * 100
        
        cost_diff_pct = None
        
        # 3. Optional VRP Run
        if run_vrp:
            dist_matrix_float = nx.floyd_warshall_numpy(data['graph'], weight='weight')
            dist_matrix_float = np.nan_to_num(dist_matrix_float, posinf=999999)
            dist_matrix = dist_matrix_float.astype(int).tolist()
            
            demands_true = calculate_demands(data['od_pairs'], data['OD_true'], nodes)
            demands_est = calculate_demands(data['od_pairs'], OD_est, nodes)
            
            demands_true[0] = 0
            demands_est[0] = 0
            
            # Create a binding capacity to ensure routes actually change
            # based on the demands. If capacity is infinite, routes will be identical.
            total_demand = max(np.sum(demands_true), np.sum(demands_est))
            num_vehicles = max(5, dests)
            vehicle_capacity = max(10, int(total_demand / (num_vehicles * 0.7))) 
            
            # Ensure we have enough vehicles if the random demands are very high
            if total_demand > num_vehicles * vehicle_capacity:
                num_vehicles = int(total_demand / vehicle_capacity) + 2
            
            solver_true = VRPSolver(dist_matrix, demands_true, num_vehicles, vehicle_capacity, depot_index=0)
            cost_true = solver_true.solve()['total_distance']
            
            solver_est = VRPSolver(dist_matrix, demands_est, num_vehicles, vehicle_capacity, depot_index=0)
            cost_est = solver_est.solve()['total_distance']
            
            if cost_true > 0:
                cost_diff_pct = ((cost_est - cost_true) / cost_true) * 100
            else:
                cost_diff_pct = 0.0
                
        return {
            "success": True,
            "Count_MAE": count_mae,
            "OD_Error_Pct": od_error,
            "Cost_Diff_Pct": cost_diff_pct
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

def run_test_suite(name: str, scenarios: List[Dict[str, Any]], run_vrp: bool = False) -> None:
    """
    Runs a list of scenarios, aggregates the results, and prints a formatted block.
    """
    print(f"\n[{name}]")
    print("-" * 60)
    
    count_maes = []
    od_errors = []
    cost_diffs = []
    failures = 0
    
    start_time = time.time()
    
    for i, kwargs in enumerate(scenarios):
        # Update kwargs with our VRP preference
        kwargs['run_vrp'] = run_vrp
        result = run_scenario(**kwargs)
        
        if result['success']:
            count_maes.append(result['Count_MAE'])
            od_errors.append(result['OD_Error_Pct'])
            if run_vrp and result['Cost_Diff_Pct'] is not None:
                cost_diffs.append(result['Cost_Diff_Pct'])
        else:
            failures += 1
            
    elapsed = time.time() - start_time
    
    # Calculate aggregates
    if len(count_maes) > 0:
        mean_mae = np.mean(count_maes)
        mean_od_err = np.mean(od_errors)
        std_od_err = np.std(od_errors)
        
        print(f"Runs completed : {len(scenarios) - failures} / {len(scenarios)} (in {elapsed:.2f}s)")
        print(f"Avg Sensor MAE : {mean_mae:.2f} cars")
        print(f"Avg True Error : {mean_od_err:.1f}% (±{std_od_err:.1f}%)")
        
        if run_vrp and len(cost_diffs) > 0:
            mean_cost_diff = np.mean(cost_diffs)
            print(f"Avg VRP Cost   : {mean_cost_diff:+.1f}% difference vs Ideal")
    else:
        print("All runs failed for this scenario.")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Robustness Tester for OD Matrix Challenge")
    parser.add_argument("--vrp", action="store_true", help="Include VRP solver in tests (slower)")
    args = parser.parse_args()

    print("=" * 60)
    print(" ROBUSTNESS TEST SUITE")
    print("=" * 60)
    
    # 1. Consistency Test (Same params, different random seeds)
    consistency_scenarios = [
        {"nodes": 15, "origins": 5, "dests": 5, "noise": 1.0, "reg": 0.5, "seed": s} 
        for s in range(100, 110)
    ]
    run_test_suite("Consistency (10 random seeds)", consistency_scenarios, run_vrp=args.vrp)
    
    # 2. Sensor Failure Test (Varying Noise, fixed seed)
    for noise_level in [0.0, 2.0, 5.0]:
        noise_scenarios = [
            {"nodes": 15, "noise": noise_level, "seed": s} for s in range(200, 205)
        ]
        run_test_suite(f"Sensor Noise Level: {noise_level}", noise_scenarios, run_vrp=args.vrp)

    # 3. Hyperparameter Test (Varying L2 Penalty)
    for reg_weight in [0.0, 0.5, 5.0]:
        reg_scenarios = [
            {"nodes": 15, "noise": 1.5, "reg": reg_weight, "reg_type": "l2", "seed": s} for s in range(300, 305)
        ]
        run_test_suite(f"L2 Regularization Weight: {reg_weight}", reg_scenarios, run_vrp=args.vrp)

    # 4. Scalability Test
    scale_scenarios = [
        {"nodes": 40, "origins": 10, "dests": 10, "noise": 1.0, "reg": 0.5, "seed": s} 
        for s in range(400, 403)
    ]
    run_test_suite("Scalability (Large City: 40 Nodes, 100 OD Pairs)", scale_scenarios, run_vrp=args.vrp)
    
    print("\n" + "=" * 60)
    print(" TESTING COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
