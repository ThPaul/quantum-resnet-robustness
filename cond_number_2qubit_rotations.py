import numpy as np
import matplotlib.pyplot as plt
from numpy import kron


def Rx(theta):
    return np.array([
        [np.cos(theta / 2), -1j * np.sin(theta / 2)],
        [-1j * np.sin(theta / 2), np.cos(theta / 2)]
    ])


def Ry(theta):
    return np.array([
        [np.cos(theta / 2), -np.sin(theta / 2)],
        [np.sin(theta / 2), np.cos(theta / 2)]
    ])


def Rz(theta):
    return np.array([
        [np.exp(-1j * theta / 2), 0],
        [0, np.exp(1j * theta / 2)]
    ])


CNOT = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0]
])


def build_A(W, beta):
    I = np.eye(W.shape[0])
    return (1 - beta) * I + beta * W


def compute_cond_grid(rotation_func, apply_cnot, beta=0.4, resolution=50):
    θ_vals = np.linspace(0, np.pi, resolution)
    cond_grid = np.zeros((resolution, resolution))

    for i, θ1 in enumerate(θ_vals):
        for j, θ2 in enumerate(θ_vals):
            R1 = rotation_func(θ1)
            R2 = rotation_func(θ2)
            W = kron(R1, R2)
            if apply_cnot:
                W = CNOT @ W
            A = build_A(W, beta)
            cond_grid[j, i] = np.linalg.cond(A)
    return cond_grid


def save_plot(cond_grid, fname, vmin, vmax):
    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=100)
    ax.imshow(cond_grid, extent=(0, np.pi, 0, np.pi), origin='lower',
              aspect='auto', cmap='viridis', vmin=vmin, vmax=vmax)
    ax.axis('off')  # remove axes
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # no padding
    fig.savefig(fname, bbox_inches='tight', pad_inches=0)
    print(f"Saved: {fname}")
    plt.close()


def save_colorbar(vmin, vmax, cmap='viridis'):
    fig, ax = plt.subplots(figsize=(1.5, 5))
    norm = plt.Normalize(vmin, vmax)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax)
    cb.set_label('Condition Number')
    fig.savefig("shared_colorbar.png", bbox_inches='tight')
    print("Saved: shared_colorbar.png")
    plt.close()


rotations = {
    "Rx ⊗ Rx": Rx,
    "Ry ⊗ Ry": Ry,
    "Rz ⊗ Rz": Rz,
}

results = {}
all_conds = []

# First, compute all condition grids
for name, func in rotations.items():
    for apply_cnot in [False, True]:
        key = (name, apply_cnot)
        cond_grid = compute_cond_grid(func, apply_cnot)
        results[key] = cond_grid
        all_conds.append(cond_grid)

# Determine global vmin, vmax for color scale
vmin = min(np.min(grid) for grid in all_conds)
vmax = max(np.max(grid) for grid in all_conds)

# Save shared colorbar
save_colorbar(vmin, vmax)

# Save all plots using same color scale
for (name, apply_cnot), cond_grid in results.items():
    fname = name.replace(" ", "_") + ("_cnot" if apply_cnot else "") + ".png"
    save_plot(cond_grid, fname, vmin, vmax)
