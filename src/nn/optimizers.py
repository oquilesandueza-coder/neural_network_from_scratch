import numpy as np

class SGD:
    def __init__(self, layers, lr=0.1):
        self.layers = layers
        self.lr = lr

    def step(self):
        for layer in self.layers:
            if hasattr(layer, 'W'):
                layer.W -= self.lr * layer.dW
                layer.b -= self.lr * layer.db


class Momentum:
    def __init__(self, layers, lr=0.05, beta=0.9):
        self.layers = layers
        self.lr = lr
        self.beta = beta

        self.vW = {}
        self.vb = {}
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'W'):
                self.vW[i] = np.zeros_like(layer.W)
                self.vb[i] = np.zeros_like(layer.b)

    def step(self):
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'W'):

                self.vW[i] = self.beta * self.vW[i] + layer.dW
                self.vb[i] = self.beta * self.vb[i] + layer.db
                
                layer.W -= self.lr * self.vW[i]
                layer.b -= self.lr * self.vb[i]


class Adam:
    def __init__(self, layers, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.layers = layers
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0  

        self.mW, self.vW = {}, {}
        self.mb, self.vb = {}, {}
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'W'):
                self.mW[i] = np.zeros_like(layer.W)
                self.vW[i] = np.zeros_like(layer.W)
                self.mb[i] = np.zeros_like(layer.b)
                self.vb[i] = np.zeros_like(layer.b)

    def step(self):
        self.t += 1
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'W'):

                self.mW[i] = self.beta1 * self.mW[i] + (1 - self.beta1) * layer.dW
                self.mb[i] = self.beta1 * self.mb[i] + (1 - self.beta1) * layer.db
                
                self.vW[i] = self.beta2 * self.vW[i] + (1 - self.beta2) * (layer.dW ** 2)
                self.vb[i] = self.beta2 * self.vb[i] + (1 - self.beta2) * (layer.db ** 2)
                
                mW_hat = self.mW[i] / (1 - self.beta1 ** self.t)
                mb_hat = self.mb[i] / (1 - self.beta1 ** self.t)
                vW_hat = self.vW[i] / (1 - self.beta2 ** self.t)
                vb_hat = self.vb[i] / (1 - self.beta2 ** self.t)
                
                layer.W -= self.lr * mW_hat / (np.sqrt(vW_hat) + self.eps)
                layer.b -= self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps)