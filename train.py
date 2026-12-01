from sklearn.linear_model import SGDClassifier
from load_data import load_mnist_data


def train_binary_classifier(target_digit=5):
    # Load train and test splits
    X_train, y_train, _, _ = load_mnist_data()

    # Convert labels to binary: True for target_digit, False otherwise
    y_train_binary = y_train == target_digit

    # Initialize and fit Stochastic Gradient Descent classifier
    clf = SGDClassifier(random_state=42)
    clf.fit(X_train, y_train_binary)

    return clf


if __name__ == "__main__":
    model = train_binary_classifier(target_digit=5)
    print("Binary SGD model trained successfully.")
    