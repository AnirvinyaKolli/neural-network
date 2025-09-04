import numpy as np
from nnfs.datasets import spiral_data
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
digits = load_digits()


class Activation_ReLU:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0


class Activation_Softmax_Loss_CategoricalCrossentropy:
    def forward(self, inputs, y_true):
        # Softmax
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.y_pred = self.output

        # Loss
        samples = len(inputs)
        y_pred_clipped = np.clip(self.output, 1e-7, 1 - 1e-7)
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples), y_true]
        else:
            correct_confidences = np.sum(y_pred_clipped * y_true, axis=1)
        negative_log_likelihood = -np.log(correct_confidences)
        return np.mean(negative_log_likelihood)

    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        if len(y_true.shape) == 1:
            y_true = np.eye(dvalues.shape[1])[y_true]
        self.dinputs = (dvalues - y_true) / samples


class Layer_Dense:
    def __init__(self, n_inputs, n_neurons):
        self.weights = 0.1 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)


class Optimizer_SGD:
    def __init__(self, learning_rate=1.0):
        self.learning_rate = learning_rate

    def update_params(self, layer):
        layer.weights -= self.learning_rate * layer.dweights
        layer.biases  -= self.learning_rate * layer.dbiases


X, y = digits.data, digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

dense1 = Layer_Dense(64, 1)
activation1 = Activation_ReLU()
dense2 = Layer_Dense(1, 10)
loss_activation = Activation_Softmax_Loss_CategoricalCrossentropy()
optimizer = Optimizer_SGD(learning_rate=0.01)

epochs = 1000
batch_size = 32
samples = X_train.shape[0]

losses = []
accuracies = []

for epoch in range(epochs):

    indices = np.arange(samples)
    np.random.shuffle(indices)

    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]

    for start in range(0, samples, batch_size):
        end = start + batch_size
        X_batch = X_shuffled[start:end]
        y_batch = y_shuffled[start:end]

        # Forward pass
        dense1.forward(X_batch)
        activation1.forward(dense1.output)
        dense2.forward(activation1.output)
        loss = loss_activation.forward(dense2.output, y_batch)

        # Backward pass
        loss_activation.backward(loss_activation.output, y_batch)
        dense2.backward(loss_activation.dinputs)
        activation1.backward(dense2.dinputs)
        dense1.backward(activation1.dinputs)

        # Update weights
        optimizer.update_params(dense1)
        optimizer.update_params(dense2)

    dense1.forward(X_test)
    activation1.forward(dense1.output)
    dense2.forward(activation1.output)
    predictions = np.argmax(dense2.output, axis=1)
    acc = np.mean(predictions == y_test)

    if epoch % 100 == 0:
        print(f"epoch {epoch}, loss {loss:.3f}, acc {acc:.3f}")
        losses.append(loss)
        accuracies.append(acc)

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(losses)
plt.title("Loss over epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")

dense1.forward(X_test)
activation1.forward(dense1.output)
dense2.forward(activation1.output)

for i in range(20):
    plt.imshow(X_test[i].reshape(8,8), cmap='gray')  # digits dataset is 8x8
    plt.title(f"Predicted: {predictions[i]}, True: {y_test[i]}")
    plt.show()

predictions = np.argmax(dense2.output, axis=1)
accuracy = np.mean(predictions == y_test)
print(f"Final Accuracy: {accuracy*100:.2f}%")


