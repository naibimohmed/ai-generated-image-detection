# AI-Generated Image Detection (CIFAKE)

A computer vision project that uses a Convolutional Neural Network (CNN) to classify images as **REAL** or **FAKE**.

The model is trained from scratch using TensorFlow/Keras on the CIFAKE dataset, which contains real images and AI-generated synthetic images.

## Project Overview

The goal of this project is to explore image classification with a basic CNN architecture and evaluate its ability to distinguish real images from AI-generated images.

The workflow includes:
- Downloading the CIFAKE dataset with KaggleHub.
- Preparing training, validation, and test folders.
- Resizing images to 32 × 32 pixels.
- Building a CNN with TensorFlow/Keras.
- Training the model and saving the best checkpoint.
- Evaluating the model on a separate test set.
- Predicting the class of a custom image.

## Dataset

**CIFAKE: Real and AI-Generated Synthetic Images**

- Source: [Kaggle – CIFAKE Dataset](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
- Classes: `REAL` and `FAKE`
- Image input size: 32 × 32 RGB
- Dataset download: KaggleHub

### Dataset Split Used in This Experiment

| Subset | REAL | FAKE | Total |
|---|---:|---:|---:|
| Training | 30,000 | 30,000 | 60,000 |
| Validation | 20,000 | 20,000 | 40,000 |
| Testing | 10,000 | 10,000 | 20,000 |
| **Total** | **60,000** | **60,000** | **120,000** |

The validation set is created by moving 10,000 images per class from the original training folders. The test set remains separate.

## Model Architecture

The project uses a CNN built from scratch.

Architecture:
1. Input layer (32 × 32 × 3)
2. Rescaling layer
3. Convolutional layer (32 filters, 3 × 3, ReLU)
4. Max pooling
5. Convolutional layer (32 filters, 3 × 3, ReLU)
6. Max pooling
7. Flatten
8. Dropout (0.5)
9. Dense layer (64 units, ReLU)
10. Dropout (0.5)
11. Output layer (1 unit, sigmoid)

The model contains **84,001 trainable parameters**.

## Results

The test result recorded in the original notebook is:

| Metric | Result |
|---|---:|
| Test Accuracy | **95.0%** |
| Test Loss | 0.1327 |

The reported test accuracy is from the saved best checkpoint evaluated on the test dataset.

## Project Structure

```text
AI-Generated-Image-Detection/
│
├── notebooks/
│   └── AI_Generated_Image_Detection_CIFAKE.ipynb
│
├── models/
│   └── (trained model is not included)
│
├── results/
│   └── (optional figures and evaluation outputs)
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Technologies

- Python
- TensorFlow / Keras
- KaggleHub
- NumPy
- Matplotlib
- Pillow
- Google Colab

## Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/AI-Generated-Image-Detection.git
cd AI-Generated-Image-Detection
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

The recommended way to run the notebook is **Google Colab**:

1. Open `notebooks/AI_Generated_Image_Detection_CIFAKE.ipynb` in Google Colab.
2. Select a GPU runtime if available.
3. Run the notebook cells from top to bottom.
4. KaggleHub downloads the public CIFAKE dataset.
5. The notebook prepares the dataset, trains the CNN, and evaluates the best saved checkpoint.
6. Use the final prediction cell to test a custom image.

No Kaggle API key is required for downloading this public dataset through KaggleHub.

## Notes

- The dataset and trained model weights are not included in this repository.
- The notebook saves the best model checkpoint to `models/convnet_from_scratch.keras`.
- Training time can vary depending on the hardware and runtime.
- The reported 95.0% accuracy is the result recorded in the supplied experiment; it is not a guarantee that every new training run will produce exactly the same result.

## Future Improvements

- Add precision, recall, F1-score, and a confusion matrix.
- Compare the custom CNN with transfer learning models such as ResNet50 and EfficientNet.
- Experiment with different image sizes and data augmentation.
- Build a small interface for uploading images and viewing predictions.

## Author

**Mohamed Naibi**

- GitHub: [@naibimohmed](https://github.com/naibimohmed)
- LinkedIn: [Mohamed Naibi](https://www.linkedin.com/in/mohamed-naibi-979664352/)
- Email: [naibi5555@gmail.com](mailto:naibi5555@gmail.com)

---

*This project was developed as a practical learning exercise in Computer Vision and Deep Learning.*
