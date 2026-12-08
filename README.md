# Neural Network & Optimization Engine from Scratch (Pure NumPy)

A modular implementation of a Deep Neural Network (MLP) and three classic optimization algorithms (**SGD**, **Momentum**, and **Adam**) built from scratch using only **Python and NumPy**—without any Deep Learning frameworks (PyTorch/TensorFlow).

This project demonstrates the mathematical and computational foundations behind the forward pass, analytical gradient computation via backpropagation, and the convergence dynamics of different optimizers on the **MNIST** dataset.

---

## Project Architecture

```text
Proj1_neural_network_from_scratch/
├── assets/                     # Output plots and error analysis figures
├── notebooks/
│   └── demo_experimentos.ipynb # Interactive notebook with step-by-step execution
├── src/nn/
│   ├── layers.py               # Linear (He Initialization) and ReLU layers
│   ├── losses.py               # Fused Softmax + Cross-Entropy (Log-Sum-Exp trick)
│   ├── optimizers.py           # Hand-coded SGD, Momentum, and Adam optimizers
│   └── data_loader.py          # Automatic MNIST download and preprocessing
├── train_and_compare.py        # Main benchmarking and plotting script
├── visualizar_errores.py       # Visual inspection script for misclassified samples
└── requirements.txt