import os
import argparse
import logging
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data():
    """Lengths and preprocesses the MNIST dataset."""
    logging.info("Loading MNIST data...")
    try:
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        raise

    # Scale images to the [0, 1] range
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Make sure images have shape (28, 28, 1)
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    logging.info(f"x_train shape: {x_train.shape}")
    logging.info(f"{x_train.shape[0]} train samples")
    logging.info(f"{x_test.shape[0]} test samples")

    # Convert class vectors to binary class matrices
    num_classes = 10
    y_train = keras.utils.to_categorical(y_train, num_classes)
    y_test = keras.utils.to_categorical(y_test, num_classes)

    return (x_train, y_train), (x_test, y_test)

def build_model(input_shape, num_classes):
    """Builds a CNN model."""
    logging.info("Building model...")
    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.summary(print_fn=logging.info)
    return model

def train_model(model, x_train, y_train, batch_size, epochs, validation_split=0.1):
    """Trains the model."""
    logging.info(f"Training model with batch_size={batch_size}, epochs={epochs}...")
    
    callbacks = [
        keras.callbacks.ModelCheckpoint("mnist_best_model.keras", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

    history = model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1 # Show progress bar
    )
    return history

def evaluate_model(model, x_test, y_test):
    """Evaluates the model on test data."""
    logging.info("Evaluating model...")
    score = model.evaluate(x_test, y_test, verbose=0)
    logging.info(f"Test loss: {score[0]:.4f}")
    logging.info(f"Test accuracy: {score[1]:.4f}")
    return score

def main():
    parser = argparse.ArgumentParser(description="Train a CNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs to train.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training.")
    args = parser.parse_args()

    try:
        (x_train, y_train), (x_test, y_test) = load_data()
        
        input_shape = x_train.shape[1:]
        num_classes = 10
        
        model = build_model(input_shape, num_classes)
        
        train_model(model, x_train, y_train, args.batch_size, args.epochs)
        
        # Load best weights if we saved them, though EarlyStopping restores best weights automatically if restore_best_weights=True
        # But ModelCheckpoint saves to a file, so we can verify the file exists.
        if os.path.exists("mnist_best_model.keras"):
             logging.info("Loading best model from checkpoint...")
             model = keras.models.load_model("mnist_best_model.keras")

        evaluate_model(model, x_test, y_test)
        
        logging.info("Done.")

    except Exception as e:
        logging.error(f"An error occurred: {e}")
        exit(1)

if __name__ == "__main__":
    main()
