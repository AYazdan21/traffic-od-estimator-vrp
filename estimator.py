from typing import Dict, Optional

import cvxpy as cp
import numpy as np

class ODEstimator:
    def __init__(self, P_matrix: np.ndarray, link_counts_obs: np.ndarray, 
                 regularization_weight: float = 0.1, reg_type: str = 'l1',
                 solver: Optional[str] = None) -> None:
        self.P = P_matrix
        self.link_counts = link_counts_obs
        self.lambda_reg = regularization_weight
        self.reg_type = reg_type.lower()
        self.num_edges, self.num_od_pairs = self.P.shape
        self.OD_est = None
        self.solver = solver
        self.used_solver = None

    def estimate(self) -> np.ndarray:
        OD_var = cp.Variable(self.num_od_pairs)

        # Reconstruction Error: How well does our guess match the sensors?
        reconstruction_error = cp.sum_squares(self.P @ OD_var - self.link_counts)
        
        # Regularization Penalty
        if self.reg_type == 'l1':
            regularization = self.lambda_reg * cp.norm(OD_var, 1)
        else: # l2
            regularization = self.lambda_reg * cp.sum_squares(OD_var)
    
        objective = cp.Minimize(reconstruction_error + regularization)
        constraints = [OD_var >= 0]
        
        problem = cp.Problem(objective, constraints)
        problem.solve(solver=self.solver)
        
        self.used_solver = problem.solver_stats.solver_name
        
        if problem.status not in ["optimal", "optimal_inaccurate"]:
            raise Exception("Solver could not find an optimal solution!")
            
        self.OD_est = np.maximum(OD_var.value, 0)
        
        # round to integer
        self.OD_est = np.round(self.OD_est)
        
        return self.OD_est

    def evaluate(self, OD_true: np.ndarray) -> Dict[str, float]:
        if self.OD_est is None:
            raise Exception("You must call estimate() before evaluate()")
            
        # Reconstruction Error (How well we match the sensors)
        reconstructed_counts = np.dot(self.P, self.OD_est)
        reconstruction_norm = np.linalg.norm(reconstructed_counts - self.link_counts)
        count_mae = np.mean(np.abs(reconstructed_counts - self.link_counts))
        
        # True Error (How well we matched the secret true OD matrix)
        od_mae = np.mean(np.abs(self.OD_est - OD_true))
        od_rmse = np.sqrt(np.mean((self.OD_est - OD_true)**2))
        
        # Calculate Relative Error
        total_true_trips = np.sum(OD_true)
        if total_true_trips > 0:
            relative_error = np.sum(np.abs(self.OD_est - OD_true)) / total_true_trips
        else:
            relative_error = 0.0

        return {
            "Reconstruction_Norm": reconstruction_norm,
            "Count_MAE": count_mae,
            "OD_MAE": od_mae,
            "OD_RMSE": od_rmse,
            "OD_Relative_Error": relative_error
        }

if __name__ == "__main__":
    from generator import DataGenerator
    
    print("Generating simulated town...")
    gen = DataGenerator(num_nodes=15, edge_prob=0.3, num_origins=4, num_destinations=4, seed=42)
    data = gen.generate_all(noise_std=1.0)
    
    print("Running OD Estimator...")
    # lambda_reg is a parameter you can tune. Higher values smooth out the trips more.
    estimator = ODEstimator(data['P_matrix'], data['link_counts'], regularization_weight=0.5)
    est_matrix = estimator.estimate()
    
    metrics = estimator.evaluate(data['OD_true'])
    
    print("\n--- Evaluation Results ---")
    print(f"Algorithm Selected: {estimator.used_solver}")
    print(f"Reconstruction Norm (L2): {metrics['Reconstruction_Norm']:.2f}")
    print(f"Reconstruction Error (Count MAE): {metrics['Count_MAE']:.2f} cars off per sensor")
    print(f"True Error (OD MAE): {metrics['OD_MAE']:.2f} trips off per OD pair")
    print(f"True Error (OD RMSE): {metrics['OD_RMSE']:.2f}")
    print(f"Total Relative Error: {metrics['OD_Relative_Error']*100:.1f}%")
    print("\nNotice how the Reconstruction Error is low, but the True Error might still be high!")
    print("This perfectly illustrates the 'Underdetermined' nature of the challenge.")
