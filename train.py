import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.nn.layers import Linear, ReLU
from src.nn.losses import SoftmaxCrossEntropy
from src.nn.optimizers import SGD, Momentum, Adam
from src.nn.data_loader import load_mnist


def create_network(seed=42):
    np.random.seed(seed)
    return [
        Linear(784, 128),
        ReLU(),
        Linear(128, 64),
        ReLU(),
        Linear(64, 10)
    ]


def predict(network, X):
    output = X
    for layer in network:
        output = layer.forward(output)
    return np.argmax(output, axis=1)


def train_experiment(name, network, optimizer, X_train, Y_train, X_test, y_test_raw, epochs=5, batch_size=128):
    print(f"\n--- Training with {name} ---")
    criterion = SoftmaxCrossEntropy()
    num_samples = X_train.shape[0]
    loss_history = []
    test_acc_history = []

    for epoch in range(epochs):
        np.random.seed(epoch)
        indices = np.random.permutation(num_samples)
        X_shuffled = X_train[indices]
        Y_shuffled = Y_train[indices]

        for start in range(0, num_samples, batch_size):
            X_batch = X_shuffled[start:start + batch_size]
            Y_batch = Y_shuffled[start:start + batch_size]

            output = X_batch
            for layer in network:
                output = layer.forward(output)
            loss = criterion.forward(output, Y_batch)
            loss_history.append(loss)

            grad = criterion.backward()
            for layer in reversed(network):
                grad = layer.backward(grad)

            optimizer.step()

        test_preds = predict(network, X_test)
        acc = np.mean(test_preds == y_test_raw) * 100
        test_acc_history.append(acc)
        print(f"Epoch {epoch + 1}/{epochs} | Last batch loss: {loss:.4f} | Test Accuracy: {acc:.2f}%")

    final_preds = predict(network, X_test)
    return loss_history, test_acc_history, final_preds


def smooth(values, window=30):
    return np.convolve(values, np.ones(window) / window, mode='valid')


if __name__ == "__main__":
    X_train, Y_train, X_test, Y_test, y_test_raw = load_mnist()

    experiments = [
        ("SGD (lr=0.1)", create_network(42), lambda r: SGD(r, lr=0.1)),
        ("Momentum (lr=0.05, b=0.9)", create_network(42), lambda r: Momentum(r, lr=0.05, beta=0.9)),
        ("Adam (lr=0.001)", create_network(42), lambda r: Adam(r, lr=0.001))
    ]

    results = {}
    for name, network, build_opt in experiments:
        opt = build_opt(network)
        losses, accs, preds = train_experiment(
            name, network, opt, X_train, Y_train, X_test, y_test_raw, epochs=5, batch_size=128
        )
        results[name] = (losses, accs, preds)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for name, (losses, accs, _) in results.items():
        line, = ax1.plot(losses, alpha=0.25)
        ax1.plot(smooth(losses), color=line.get_color(), linewidth=2, label=name)
        
        ax2.plot(range(1, len(accs) + 1), accs, marker='o', linewidth=2, label=name)

    ax1.set_title("Error Convergence (Cross-Entropy Loss per iteration)")
    ax1.set_xlabel("Iteration (Mini-batch)")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_title("Validation Accuracy (Test Accuracy per Epoch)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("Proj1_neural_network_from_scratch/figures/optimizers_comparison.png", dpi=150)
    print("\nPlot saved as 'optimizers_comparison.png'")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (name, (_, _, preds)) in zip(axes, results.items()):
        cm = confusion_matrix(y_test_raw, preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"Confusion Matrix\n{name}")

    plt.tight_layout()
    plt.savefig("Proj1_neural_network_from_scratch/figures/confusion_matrices.png", dpi=150)
    print("Plot saved as 'confusion_matrices.png'")
    plt.show()