import numpy as np
import cvxpy as cp
from typing import Optional, Tuple, List

class HyperparameterTuner:
    """Finds the optimal regularization weight (λ) using K-Fold Cross-Validation."""
    
    def __init__(self, P_matrix: np.ndarray, link_counts: np.ndarray,
                 reg_type: str = 'l1', seed: int = 42):
        self.P = P_matrix
        self.link_counts = link_counts
        self.reg_type = reg_type.lower()
        self.seed = seed
        self.num_edges, self.num_od_pairs = P_matrix.shape
        
        self.cv_results = []
        
    def _create_folds(self, k_folds: int) -> List[np.ndarray]:
        """Split edge indices into k folds."""
        rng = np.random.RandomState(self.seed)
        indices = np.arange(self.num_edges)
        rng.shuffle(indices)
        return np.array_split(indices, k_folds)

    def _solve_fold(self, train_indices: np.ndarray, test_indices: np.ndarray, lam: float) -> Tuple[float, float]:
        """Estimate OD using train edges, evaluate on test edges."""
        P_train = self.P[train_indices, :]
        counts_train = self.link_counts[train_indices]
        P_test = self.P[test_indices, :]
        counts_test = self.link_counts[test_indices]

        OD_var = cp.Variable(self.num_od_pairs)
        reconstruction_error = cp.sum_squares(P_train @ OD_var - counts_train)

        if self.reg_type == 'l1':
            regularization = lam * cp.norm(OD_var, 1)
        else:
            regularization = lam * cp.sum_squares(OD_var)

        objective = cp.Minimize(reconstruction_error + regularization)
        problem = cp.Problem(objective, [OD_var >= 0])
        problem.solve(verbose=False)

        if problem.status not in ["optimal", "optimal_inaccurate"]:
            return np.inf, np.inf

        od_est = np.maximum(OD_var.value, 0)

        train_error = np.mean(np.abs(P_train @ od_est - counts_train))
        test_error = np.mean(np.abs(P_test @ od_est - counts_test))

        return train_error, test_error

    def tune_cross_validation(self, lambda_grid: np.ndarray, k_folds: int = 5) -> float:
        """
        Method: K-Fold Cross Validation.
        Does NOT use OD_true. Uses edge hold-outs to find the best generalized λ.
        """
        folds = self._create_folds(k_folds)
        self.cv_results = []

        print(f"\n{'='*60}")
        print(f"  K-FOLD CROSS-VALIDATION (k={k_folds})")
        print(f"{'='*60}")
        print(f"{'λ':>10s} | {'Train MAE':>10s} | {'Test MAE':>10s} | {'Std':>8s}")
        print("-" * 48)

        for lam in lambda_grid:
            train_errs, test_errs = [], []

            for fold_idx in range(k_folds):
                test_idx = folds[fold_idx]
                train_idx = np.concatenate([folds[j] for j in range(k_folds) if j != fold_idx])
                train_err, test_err = self._solve_fold(train_idx, test_idx, lam)
                train_errs.append(train_err)
                test_errs.append(test_err)

            result = {
                'lambda': lam,
                'mean_train': np.mean(train_errs),
                'mean_test': np.mean(test_errs),
                'std_test': np.std(test_errs),
            }
            self.cv_results.append(result)
            print(f"{lam:10.4f} | {result['mean_train']:10.4f} | {result['mean_test']:10.4f} | {result['std_test']:8.4f}")

        best_lambda = min(self.cv_results, key=lambda x: x['mean_test'])['lambda']
        print(f"\n★ Best λ (CV) = {best_lambda:.4f}")
        return best_lambda
