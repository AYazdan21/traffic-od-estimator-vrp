import numpy as np
import warnings
warnings.filterwarnings('ignore')
from generator import DataGenerator
from estimator import ODEstimator

def compare_regularizations(nodes=20, origins=5, dests=8, noise=1.5, reg_weight=0.5, num_seeds=20):
    l1_errors = []
    l2_errors = []
    
    print(f"Testing L1 vs L2 Regularization across {num_seeds} different simulated cities...")
    for seed in range(400, 400 + num_seeds):
        gen = DataGenerator(num_nodes=nodes, edge_prob=0.3, num_origins=origins, num_destinations=dests, seed=seed)
        data = gen.generate_all(noise_std=noise)
        
        # L1 Estimation
        est_l1 = ODEstimator(data['P_matrix'], data['link_counts'], regularization_weight=reg_weight, reg_type='l1')
        est_l1.estimate()
        l1_err = est_l1.evaluate(data['OD_true'])['OD_Relative_Error'] * 100
        l1_errors.append(l1_err)
        
        # L2 Estimation
        est_l2 = ODEstimator(data['P_matrix'], data['link_counts'], regularization_weight=reg_weight, reg_type='l2')
        est_l2.estimate()
        l2_err = est_l2.evaluate(data['OD_true'])['OD_Relative_Error'] * 100
        l2_errors.append(l2_err)

    print("\n--- Final Results ---")
    print(f"L1 (Lasso) Average True Error: {np.mean(l1_errors):.2f}% (Std: {np.std(l1_errors):.2f}%)")
    print(f"L2 (Ridge) Average True Error: {np.mean(l2_errors):.2f}% (Std: {np.std(l2_errors):.2f}%)")

    if np.mean(l1_errors) < np.mean(l2_errors):
        print("\nWINNER: L1 Regularization performed better!")
    else:
        print("\nWINNER: L2 Regularization performed better!")

if __name__ == "__main__":
    compare_regularizations()
