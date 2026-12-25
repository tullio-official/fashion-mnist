# Fashion-MNIST: CNN vs random forest

Compares two image classifiers on small photos of clothes, to evaluate which one an online shop should use to sort its products.

The notebook trains a convolutional neural network (CNN) with Keras and a random forest with scikit-learn on the same 54,000 images, holds out 6,000 more to decide when the CNN stops training, and tests both models on 10,000 images they have never seen. It compares them class by class, looks at the shirts the CNN gets wrong, measures training time, prediction time and model size, and repeats the training with two other seeds.

## Dataset

Fashion-MNIST: 70,000 greyscale images of Zalando products, 28 × 28 pixels, divided into 10 classes. Keras downloads it on the first run. Licence: MIT.

https://github.com/zalandoresearch/fashion-mnist

> Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms*. arXiv. https://doi.org/10.48550/arXiv.1708.07747

## Setup

Python 3.13 (the results below come from Python 3.13.7 on Windows).

```bash
pip install -r requirements.txt
```

## Run

Open `Fashion-MNIST CNN and Random Forest.ipynb` in Jupyter or VS Code and run all cells. Everything runs on the CPU. The CNN is trained 3 times, at about 3 seconds per epoch and 38 to 53 epochs per run on a desktop processor.

The seed is fixed at 42392. On another machine, the CNN's results can differ slightly.

## Results

Scored on the 10,000 test images:

|                                    | CNN    | Random forest |
| ---------------------------------- | ------ | ------------- |
| Test accuracy                      | 0.9116 | 0.8779        |
| Mean test accuracy, three seeds    | 0.9137 | 0.8760        |
| Training time                      | 158.7 s | 5.8 s        |
| Prediction time, 10,000 images     | 0.46 s | 0.06 s        |
| Size on disk                       | 0.45 MB | 117.13 MB    |

**Recommendation:** use the CNN. On 10,000 photos it makes about 340 fewer mistakes than the random forest, and it still sorts them in under half a second. Real product photos are larger and in colour, so a shop should train it again on its own photos first.

Most of the CNN's mistakes are between similar tops:

![Confusion matrix of the CNN on the test set](Figures/cnn_confusion_matrix.png)

Shirts are the weakest class for both models. The CNN recognises 69.1% of them and the random forest 59.4%, because collars and buttons almost disappear at 28 × 28 pixels. These are the first 10 test shirts the CNN got wrong and what it predicted for them:

![10 misclassified shirts with the predicted class](Figures/misclassified_shirts.png)

## Sources

The network's layers come from Chollet's Keras example, and the data handling, optimiser and loss from the TensorFlow tutorial. The random forest uses the best settings from Xiao et al. (2017).

- Chollet, F. (2020). *Simple MNIST convnet*. Keras. https://keras.io/examples/vision/mnist_convnet/
- TensorFlow. (2024). *Basic classification: Classify images of clothing*. https://www.tensorflow.org/tutorials/keras/classification
