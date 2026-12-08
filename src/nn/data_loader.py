import os
import urllib.request
import numpy as np

def load_mnist():
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    file_path = "Proj1_neural_network_from_scratch/mnist.npz"
    
    if not os.path.exists(file_path):
        print("Downloading MNIST (11 MB)...")
        urllib.request.urlretrieve(url, file_path)
        
    with np.load(file_path) as datos:
        X_train = datos['x_train'].reshape(-1, 784).astype(np.float32) / 255.0
        y_train_raw = datos['y_train']
        X_test = datos['x_test'].reshape(-1, 784).astype(np.float32) / 255.0
        y_test_raw = datos['y_test']
        
    Y_train = np.zeros((y_train_raw.size, 10), dtype=np.float32)
    Y_train[np.arange(y_train_raw.size), y_train_raw] = 1.0
    
    Y_test = np.zeros((y_test_raw.size, 10), dtype=np.float32)
    Y_test[np.arange(y_test_raw.size), y_test_raw] = 1.0
    
    print(f"Done -> Train: {X_train.shape} | Test: {X_test.shape}")
    return X_train, Y_train, X_test, Y_test, y_test_raw