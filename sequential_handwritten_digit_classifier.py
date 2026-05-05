import csv
import os
import tensorflow as tf

from keras import Sequential
from keras.layers import Dense, Flatten
from keras.losses import SparseCategoricalCrossentropy #Importing the loss function 'Sparse Categorical Crossentropy' as this is a multi-class classification problem

#Loading the MNIST dataset by splitting the dataset into train and test data
(X_train, Y_train), (X_test, Y_test) = tf.keras.datasets.mnist.load_data()

#Normalizing both the training data and test data
X_train = X_train/255.0
X_test = X_test/255.0

#Define the model
model = Sequential([
    Flatten(input_shape=(28, 28)), #Flattening the 28 x 28 images to a single layer (vector) with 784 entries
    Dense(units=256, activation='relu'),
    Dense(units=10, activation='softmax')
])

#Compiling the model, along with the optimization algorithm, loss function and evaluation metrics
model.compile(
    optimizer='adam',
    loss=SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# Training the model with a validation split
history = model.fit(
    X_train,
    Y_train,
    epochs=5
)

#Obtaining and printing the loss and accuracy associated with model performance on test data
test_loss, test_accuracy = model.evaluate(X_test, Y_test)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")