# MNIST Handwritten Digit Classification with a Sequential Neural Network

This project trains a simple feedforward neural network to classify handwritten digits from the MNIST dataset. 

## Objective

The objective of this project is to gain hands-on experience with implementing a supervised learning model using high-level deep learning libraries such as TensorFlow and Keras.

The project focuses on the basic machine learning workflow:

1. loading a dataset
2. preprocessing input data
3. defining a neural network architecture
4. compiling and training the model
5. evaluating model performance
6. comparing simple architectural variations

## Project Structure

```text
.
├── Images/
├── README.md
├── requirements.txt
└── sequential_handwritten_digit_classifier.py

```

## Dataset

I used the MNIST dataset available in Keras to train the model.

## Model Architecture

The model uses a simple Sequential architecture consisting of a Flatten layer, one Dense hidden layer with ReLU activation, and a final Dense output layer with softmax activation for 10-class classification.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python sequential_handwritten_digit_classifier.py
```

## Experimental Results

| Architecture | Epochs | Test Accuracy | Test Loss |
|---|---:|---:|---:|
| 1 Dense layer, 25 units | 5 | 0.9564 | 0.1439 |
| 1 Dense layer, 25 units | 10 | 0.9636 | 0.1321 |
| 1 Dense layer, 64 units | 5 | 0.9742 | 0.0821 |
| 1 Dense layer, 128 units | 5 | 0.9759 | 0.0790 |
| 1 Dense layer, 128 units | 10 | 0.9784 | 0.0780 |
| 1 Dense layer, 256 units | 5 | 0.9789 | 0.0708 |
| 1 Dense layer, 256 units | 10 | 0.9802 | 0.0811 |
| 2 Dense layers, 25 units | 5 | 0.9624 | 0.1338 |
| 2 Dense layers, 25 units | 10 | 0.9622 | 0.1279 |
| 2 Dense layers, 64 units | 5 | 0.9722 | 0.0899 |
| 2 Dense layers, 64 units | 10 | 0.9741 | 0.1029 |
| 2 Dense layers, 128 units | 5 | 0.9757 | 0.0811 |
| 2 Dense layers, 128 units | 10 | 0.9765 | 0.1095 |
| 2 Dense layers, 256 units | 5 | 0.9792 | 0.0774 |
| 2 Dense layers, 256 units | 10 | 0.9765 | 0.1108 |

## Observations

The best raw test accuracy was obtained by the model with one hidden Dense layer containing 256 units trained for 10 epochs. However, the lowest test loss was obtained by the model with one hidden Dense layer containing 256 units trained for 5 epochs.

Overall, increasing the number of units improved performance more consistently than adding a second hidden Dense layer. The 25-unit models appeared to be under-capacity, while increasing from 128 to 256 units produced smaller gains, suggesting diminishing returns.

These results should be interpreted as an initial exploratory comparison. In a more rigorous workflow, a validation set should be used for model selection, with the test set reserved for final evaluation only.