import pickle
import torch
import circuit
import numpy as np
from scipy.linalg import expm
from collections import defaultdict
import argparse
from pathlib import Path


def ry(theta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s], [s, c]])


def rz(theta):
    return np.array([
        [np.exp(-1j * theta / 2), 0],
        [0, np.exp(1j * theta / 2)]
    ])


def extract_matrices(model):
    theta_values = [theta.detach().numpy() for theta in model.theta_layers]
    n_qubits = model.n_qubits

    def cnot_matrix(n, control, target):
        dim = 2 ** n
        CNOT = np.zeros((dim, dim), dtype=complex)
        for i in range(dim):
            bits = [(i >> k) & 1 for k in reversed(range(n))]
            if bits[control] == 0:
                j = i
            else:
                bits[target] ^= 1
                j = sum([bits[k] << (n - 1 - k) for k in range(n)])
            CNOT[i, j] = 1
        return CNOT

    CNOT_layer = np.eye(2 ** n_qubits, dtype=complex)
    for i in range(n_qubits):
        control = i
        target = (i + 1) % n_qubits
        CNOT_layer = cnot_matrix(n_qubits, control, target) @ CNOT_layer

    matrices = []
    for theta_layer in theta_values:
        single_qubit_ops = [rz(theta[1]) @ ry(theta[0])
                            for theta in theta_layer]
        U_local = single_qubit_ops[0]
        for op in single_qubit_ops[1:]:
            U_local = np.kron(U_local, op)

        full_U = CNOT_layer @ U_local
        matrices.append(full_U)

    return matrices


def generate_noise_samples(num_noises, dim):
    hermitian_matrices = []
    for _ in range(num_noises):
        A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
        H = (A + A.conj().T) / 2
        spectral_norm = np.linalg.norm(H, 2)
        H_normalized = H / spectral_norm
        hermitian_matrices.append(H_normalized)
    return np.array(hermitian_matrices)


def calculate_robustness_accuracy_stacked_unitary(model, X_tests, y_tests, H_matrices, epsilon, final_matrix):
    X_tests = np.asarray(X_tests)
    y_tests = np.asarray(y_tests)
    H_matrices = np.asarray(H_matrices)

    num_dists, num_samples, dim = X_tests.shape
    num_noises = H_matrices.shape[0]

    assert dim == 4
    zz_observable = np.array([1, -1, -1, 1])

    U_noises = np.array([expm(-1j * epsilon * H) for H in H_matrices])

    X_exp = X_tests[None, :, :, :]
    U_exp = U_noises[:, None, None, :, :]

    noisy_data = np.matmul(U_exp, X_exp[..., None]).squeeze(-1)

    flat_noisy = noisy_data.reshape(-1, dim)
    transformed = (final_matrix @ flat_noisy.T).T
    transformed /= np.linalg.norm(transformed, axis=-1, keepdims=True)

    probs = np.abs(transformed) ** 2
    expectations = probs @ zz_observable
    pred_probs = (1 + expectations) / 2
    preds = (pred_probs > 0.5).astype(int)

    preds = preds.reshape(num_noises, num_dists, num_samples)
    y_true = np.broadcast_to(y_tests[None, :, :], preds.shape)

    accuracies = np.mean(preds == y_true, axis=-1)
    min_accuracies = np.min(accuracies, axis=0)
    return np.min(min_accuracies)


def bce_loss_from_probs(probs, labels):
    eps = 1e-12
    probs = np.clip(probs, eps, 1 - eps)
    loss = - (labels * np.log(probs) + (1 - labels) * np.log(1 - probs))
    return np.mean(loss)


def compute_clean_test_loss_with_matrix(final_matrix, X_tests, y_tests, beta):
    transformed = np.einsum('ij,skj->ski', final_matrix, X_tests)
    norms = np.linalg.norm(transformed, axis=2, keepdims=True)
    transformed_normalized = transformed / norms

    zz_observable = np.array([1, -1, -1, 1], dtype=float)
    probs_amplitudes = np.abs(transformed_normalized) ** 2
    expectations = np.sum(probs_amplitudes * zz_observable, axis=2)
    pred_probs = (1 + expectations) / 2
    loss = bce_loss_from_probs(pred_probs, y_tests)
    return loss


def main(folder, num_test_sets, points_per_set, num_noise_samples):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    with open(folder / "trained_models.pkl", "rb") as f:
        all_models = pickle.load(f)

    with open(folder / "target_unitaries.pkl", "rb") as f:
        all_targets = pickle.load(f)

    best_models = {}
    grouped = defaultdict(list)

    for key, data in all_models.items():
        beta, n_qubits, run_number, target_index = key
        grouped[(beta, n_qubits, target_index)].append((key, data))

    for group_key, models in grouped.items():
        best = min(models, key=lambda item: item[1]["losses"][-1])
        best_models[best[0]] = best[1]

    np.random.seed(42)
    torch.manual_seed(42)

    dim = 4
    hermitian_noise_matrices = generate_noise_samples(num_noise_samples, dim)
    epsilons = np.linspace(0, 2.0, 21)

    for config_key, data in best_models.items():
        beta, n_layers, run_number, target_index = config_key
        n_qubits = data["n_qubits"]
        U_target = all_targets[target_index]

        print(
            f"\n[Target {target_index}] Evaluating model: beta={beta}, layers={n_layers}, run={run_number}")

        # Generate test data
        X_tests, y_tests = [], []
        for _ in range(num_test_sets):
            X, y = circuit.generate_quantum_data(
                points_per_set, U_target, n_qubits)
            X_tests.append(X)
            y_tests.append(y.numpy())

        X_tests = np.asarray(X_tests)
        y_tests = np.asarray(y_tests)

        model = circuit.QuantumClassifier(
            n_qubits=n_qubits, n_layers=n_layers, b=beta)
        model.load_state_dict(data["model_state_dict"])
        model.eval()

        matrices = extract_matrices(model)
        final_matrix = np.eye(matrices[0].shape[0])
        I = np.eye(matrices[0].shape[0])
        for mat in matrices:
            layer = (1 - beta) * I + beta * mat
            final_matrix = layer @ final_matrix

        clean_test_loss = compute_clean_test_loss_with_matrix(
            final_matrix, X_tests, y_tests, beta)
        data["test_loss"] = clean_test_loss
        print(f"Clean Test Loss (epsilon=0): {clean_test_loss:.4f}")

        singular_values = np.linalg.svd(final_matrix, compute_uv=False)
        cond_number = singular_values[0] / singular_values[-1]

        data["matrices"] = matrices
        data["final_matrix"] = final_matrix
        data["condition_number"] = cond_number
        data["robustness_accuracies"] = {}

        for epsilon in epsilons:
            print(f"  Epsilon={epsilon:.2f}")
            robustness_acc = calculate_robustness_accuracy_stacked_unitary(
                model, X_tests, y_tests, hermitian_noise_matrices, epsilon, final_matrix
            )
            data["robustness_accuracies"][epsilon] = robustness_acc

        print(f"Condition Number: {cond_number:.2f}")
        print("Robustness Accuracies:")
        for eps, acc in data["robustness_accuracies"].items():
            print(f"  ε={eps:.2f}: acc={acc:.4f}")

    output_file = folder / "best_models_with_robustness.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(best_models, f)

    print(f"\nSaved results to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate quantum classifier robustness.")
    parser.add_argument(
        "folder", type=str, help="Folder containing input pickle files and where output will be saved.")
    parser.add_argument("--num_test_sets", type=int,
                        default=100, help="Number of test sets to generate.")
    parser.add_argument("--points_per_set", type=int,
                        default=1000, help="Number of points per test set.")
    parser.add_argument("--num_noise_samples", type=int,
                        default=200, help="Number of noise samples.")

    args = parser.parse_args()
    main(args.folder, args.num_test_sets,
         args.points_per_set, args.num_noise_samples)
