import numpy as np
from sklearn.datasets import fetch_openml


def load_mnist_data():
    # Fetch MNIST dataset as NumPy arrays
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")

    X, y = mnist["data"], mnist["target"]

    # Convert string labels ('0'-'9') to integers
    y = y.astype(np.uint8)

    # Split into 60,000 train and 10,000 test samples
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist_data()
    print("Data loaded successfully.")
    print("X_train shape:", X_train.shape)
    print("X_test shape :", X_test.shape)