import pickle
import numpy as np
import torch
import random
import os
import contextlib
from joblib import Parallel, delayed, cpu_count
from circuit import QuantumClassifier, generate_quantum_data, train
from tqdm import tqdm
from tqdm_joblib import tqdm_joblib

# ========== Config ==========
n_target_matrices = 5
betas = np.array([0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0])
n_layers = 8
runs = range(50)
epochs = 200
training_size = 200
n_qubits = 2
d = 2 ** n_qubits
lambda_cond = 0.01
n_jobs = 12  # -1 = use all cores
results_dir = f"results_q{n_qubits}_l{n_layers}_c{lambda_cond}"


# ========== Utility Functions ==========

def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


@contextlib.contextmanager
def suppress_output():
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


def train_single_model(run, beta, n_layers, X_train, y_train, target_idx, U_target, epochs, lambda_cond=0.00):
    model = QuantumClassifier(n_qubits=n_qubits, n_layers=n_layers, b=beta)
    with suppress_output():
        history = train(model, X_train, y_train, epochs=epochs,
                        lr=0.005, lambda_cond=lambda_cond)

    key = (beta, n_layers, run, target_idx)
    return key, {
        "model_state_dict": model.state_dict(),
        "beta": beta,
        "run": run,
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "target_idx": target_idx,
        "epochs": epochs,
        "lr": 0.005,
        "lambda_cond": lambda_cond,
        "training_size": len(X_train),
        "losses": history["losses"],
        "accuracies": history["accuracies"],
        "min_scaling_factors": history["min_scaling_factors"],
        "min_successing_rates": history["min_successing_rates"]
    }


# ========== Prepare Grid ==========
param_grid = [
    (run, beta)
    for run in runs
    for beta in betas
]

models_per_target = len(param_grid)
total_models = models_per_target * n_target_matrices
used_cores = cpu_count() if n_jobs == -1 else n_jobs


# ========== Main Experiment Loop ==========
os.makedirs(results_dir, exist_ok=True)
all_models = {}
all_targets = {}

for target_idx in range(n_target_matrices):
    print(
        f"\n=== Generating Target Matrix #{target_idx + 1}/{n_target_matrices} ===")
    set_seed(42 + target_idx)

    real_part = np.random.randn(d, d)
    imag_part = np.random.randn(d, d)
    U_target = torch.tensor(real_part + 1j * imag_part, dtype=torch.cdouble)

    # Store target matrix
    all_targets[target_idx] = U_target

    # Generate data
    X_train, y_train = generate_quantum_data(training_size, U_target, n_qubits)

    # Save dataset
    with open(os.path.join(results_dir, f"target_{target_idx}_train_data.pkl"), "wb") as f:
        pickle.dump((X_train, y_train), f)

    # Save unitary
    with open(os.path.join(results_dir, f"target_{target_idx}_unitary.pkl"), "wb") as f:
        pickle.dump(U_target, f)

    print(
        f"→ Training {models_per_target} models for target #{target_idx}...\n")

    with tqdm_joblib(tqdm(desc=f"Training models for target {target_idx}", total=len(param_grid))):
        results = Parallel(n_jobs=n_jobs)(
            delayed(train_single_model)(
                run, beta, n_layers, X_train, y_train, target_idx, U_target, epochs, lambda_cond=lambda_cond
            )
            for (run, beta) in param_grid
        )

    all_models.update(dict(results))

# ========== Save All Results ==========

with open(os.path.join(results_dir, "trained_models.pkl"), "wb") as f:
    pickle.dump(all_models, f)

with open(os.path.join(results_dir, "target_unitaries.pkl"), "wb") as f:
    pickle.dump(all_targets, f)

print("All experiments completed and saved.")
