import numpy as np

class SoftmaxCrossEntropy:
    def __init__(self):
        self.probs = None
        self.y_true = None

    def forward(self, logits, y_true):
        self.y_true = y_true
        
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted_logits)
        
        self.probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        N = logits.shape[0]
        loss = -np.sum(y_true * np.log(self.probs + 1e-15)) / N
        return loss

    def backward(self):
        N = self.y_true.shape[0]
        grad_input = (self.probs - self.y_true) / N
        return grad_input