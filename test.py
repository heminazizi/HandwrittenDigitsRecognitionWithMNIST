import random

import matplotlib.pyplot as plt
from load_data import load_mnist_data
from train import train_binary_classifier


def test_single_sample(sample_index=0, target_digit=5):
    # Load dataset splits
    _, _, X_test, y_test = load_mnist_data()

    # Train binary classifier for target_digit
    clf = train_binary_classifier(target_digit=target_digit)

    # Select sample from test set
    image = X_test[sample_index]
    actual_digit = y_test[sample_index]
    actual_binary = actual_digit == target_digit

    # Predict binary label
    predicted_binary = clf.predict([image])[0]
    is_correct = predicted_binary == actual_binary

    print(f"Target digit : {target_digit}")
    print(f"Actual digit : {actual_digit}")
    print(f"Actual is {target_digit}? : {actual_binary}")
    print(f"Model prediction   : {predicted_binary}")
    print(f"Is prediction right? : {is_correct}")

    # Reshape 784 pixels back to 28x28 and plot
    plt.imshow(image.reshape(28, 28), cmap="binary")
    plt.title(f"Actual: {actual_digit} | Pred is {target_digit}: {predicted_binary} | Correct: {is_correct}")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":

    target_digit = random.randint(0, 9)

    sample_index = random.randint(0, 9999)

    test_single_sample(
        sample_index=sample_index,
        target_digit=target_digit
    )
