import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ========== Quantum Gate Definitions ==========

X = torch.tensor([[0, 1], [1, 0]], dtype=torch.cdouble)
Y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.cdouble)
Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.cdouble)


def RY(theta):
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    return torch.stack([
        torch.stack([c, -s], dim=-1),
        torch.stack([s,  c], dim=-1)
    ], dim=-2).to(dtype=torch.cdouble)


def RZ(theta):
    exp_minus = torch.exp(-1j * theta / 2)
    exp_plus = torch.exp(1j * theta / 2)
    return torch.stack([
        torch.stack([exp_minus, torch.zeros_like(theta)], dim=-1),
        torch.stack([torch.zeros_like(theta), exp_plus], dim=-1)
    ], dim=-2).to(dtype=torch.cdouble)


def kron_n(gates):
    result = gates[0]
    for g in gates[1:]:
        result = torch.kron(result, g)
    return result


def cnot_matrix(n, control, target):
    dim = 2 ** n
    CNOT = torch.zeros((dim, dim), dtype=torch.cdouble)
    for i in range(dim):
        bits = [(i >> k) & 1 for k in reversed(range(n))]
        if bits[control] == 0:
            j = i
        else:
            bits[target] ^= 1
            j = sum([bits[k] << (n - 1 - k) for k in range(n)])
        CNOT[i, j] = 1
    return CNOT

# ========== Quantum Classifier ==========


class QuantumClassifier(nn.Module):
    def __init__(self, n_qubits=2, n_layers=2, b=0.8):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.b = b

        self.theta_layers = nn.ParameterList([
            nn.Parameter(torch.randn(n_qubits, 2, dtype=torch.double)) for _ in range(n_layers)
        ])

        self.CNOT_layer = torch.eye(2 ** n_qubits, dtype=torch.cdouble)
        for i in range(n_qubits):
            control = i
            target = (i + 1) % n_qubits
            self.CNOT_layer = cnot_matrix(
                n_qubits, control, target) @ self.CNOT_layer

        self.M = kron_n([Z] * n_qubits)

    def get_cached_unitary(self, theta):
        single_qubit_gates = [RZ(t[1]) @ RY(t[0]) for t in theta]
        return kron_n(single_qubit_gates)

    def get_mixed_matrix(self, theta):
        """
        Calculate the mixed (non-unitary) matrix for one layer:
        (1 - b) * I + b * (CNOT_layer @ parameterized_unitary)
        """
        dim = 2 ** self.n_qubits
        I = torch.eye(dim, dtype=torch.cdouble)

        U_param = self.get_cached_unitary(theta)
        U_layer = self.CNOT_layer @ U_param
        mixed = (1 - self.b) * I + self.b * U_layer

        return mixed

    def get_full_mixed_matrix(self):
        """
        Compute the full final mixed matrix (product of all mixed matrices)
        """
        dim = 2 ** self.n_qubits
        U_total = torch.eye(dim, dtype=torch.cdouble)
        for theta in self.theta_layers:
            mixed = self.get_mixed_matrix(theta)
            U_total = mixed @ U_total
        return U_total

    def forward(self, psi_in):
        psi = psi_in
        scaling_factors = []
        for theta in self.theta_layers:
            mixed = self.get_mixed_matrix(theta)
            psi = mixed @ psi
            psi = psi / torch.norm(psi)
            scaling_factors.append(torch.norm(psi).item())

        expval = torch.real(torch.vdot(psi, self.M @ psi))
        prob = 0.5 * (expval + 1.0)
        return prob, scaling_factors

# ========== Quantum Data Generator ==========


def generate_quantum_data(n_samples, U_target, n_qubits=2, observable=None):
    """
    Generate (state, label) pairs for binary classification.
    Label is 0 if expectation value < 0, else 1.
    """
    dim = 2 ** n_qubits

    if observable is None:
        Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.cdouble)
        observable = kron_n([Z] * n_qubits)

    states = []
    labels = []

    for _ in range(n_samples):
        # Generate random pure state
        psi = torch.randn(dim, dtype=torch.cdouble)
        psi /= torch.norm(psi)

        # Apply the target unitary
        psi_out = U_target @ psi
        psi_out /= torch.norm(psi_out)

        # Compute expectation value
        expval = torch.real(torch.vdot(psi_out, observable @ psi_out)).item()

        # Binary label from sign of expectation
        label = 1.0 if expval >= 0 else 0.0

        states.append(psi)
        labels.append(label)

    labels = torch.tensor(labels, dtype=torch.double)
    return states, labels

# ========== Training ==========


def train(model, X, y, epochs=100, lr=0.005, lambda_cond=0.0):
    opt = optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCELoss()

    history = {
        "losses": [],
        "accuracies": [],
        "min_scaling_factors": [],
        "min_successing_rates": []
    }

    for epoch in range(epochs):
        opt.zero_grad()  # zero grads once per epoch

        total_loss = 0
        correct = 0
        min_scaling = 1
        min_success = 1

        # Calculate condition number if needed
        if lambda_cond != 0:
            full_mixed = model.get_full_mixed_matrix()
            singular_values = torch.linalg.svdvals(full_mixed)
            cond_number = singular_values[0] / \
                (singular_values[-1] + 1e-8)  # stabilize

        for i in range(len(X)):
            psi = X[i]
            yi = y[i]

            # Forward pass
            pred, scalings = model(psi)
            loss = loss_fn(pred, yi)

            # Accumulate classification loss
            total_loss += loss

            # Track scaling stats
            min_scaling = min(min_scaling, min(scalings))
            min_success = min(min_success, np.prod([s**2 for s in scalings]))

            # Accuracy tracking
            correct += ((pred > 0.5).double() == yi).item()

        # Add condition number penalty ONCE per epoch
        total_loss += lambda_cond * cond_number

        # Backward pass for the total loss
        total_loss.backward()
        opt.step()
        scheduler.step()

        acc = correct / len(X)

        # Record training history
        history["losses"].append(total_loss.item())
        history["accuracies"].append(acc)
        history["min_scaling_factors"].append(min_scaling)
        history["min_successing_rates"].append(min_success)

    return history
