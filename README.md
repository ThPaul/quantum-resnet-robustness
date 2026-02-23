# quantum-resnet-robustness

This repository contains the code used in our research paper.

## Files

- `circuit.py` - Core quantum circuit definitions and operations  
- `analyze.py` - Analysis tools for (trained) circuit evaluation  
- `cond_number_2qubit_rotations.py` - Condition number computation for 2-qubit rotations  
- `run_experiments.py` - Experiment runner  

## Usage

Run experiments with:

`python run_experiments.py`

Then analyze trained circuits with:

`python analyze.py <folder>`