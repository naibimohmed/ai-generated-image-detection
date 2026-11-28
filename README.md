# AI-Generated Image Detection (CIFAKE)

A Deep Learning project that uses a Convolutional Neural Network (CNN) to classify images as **REAL** or **FAKE**.

The project is based on the CIFAKE dataset, which contains real images and AI-generated synthetic images. The model is built and trained from scratch using TensorFlow/Keras.

## Project Overview

AI-generated image detection is an important task in computer vision. With the increasing quality of synthetic images, distinguishing between real and AI-generated content has become more challenging.

In this project, I developed a CNN model to perform binary image classification:

- **REAL:** Images from real-world datasets.
- **FAKE:** AI-generated synthetic images.

The project covers dataset preparation, image preprocessing, CNN architecture design, model training, and evaluation.

## Dataset

**CIFAKE: Real and AI-Generated Synthetic Images**

- Source: [Kaggle – CIFAKE Dataset](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
- Classes: REAL and FAKE
- Image size: 32 × 32 pixels
- Color channels: RGB
- Total images used: 120,000

### Dataset Split

The original training dataset was divided by moving 10,000 images from each class into a validation set.

| Subset | REAL | FAKE | Total |
|---|---:|---:|---:|
| Training | 30,000 | 30,000 | 60,000 |
| Validation | 20,000 | 20,000 | 40,000 |
| Testing | 10,000 | 10,000 | 20,000 |
| **Total** | **60,000** | **60,000** | **120,000** |

## Data Preparation

The dataset was downloaded directly from Kaggle using the Kaggle API.

The workflow includes:

1. Configure Kaggle API credentials in Google Colab Secrets.
2. Install the Kaggle package.
3. Download the CIFAKE dataset.
4. Extract the dataset into `/content/cifake`.
5. Create the validation folders.
6. Move 10,000 images per class from the training set into validation.
7. Load images and resize them to 32 × 32 pixels.

## CNN Architecture

The model was built from scratch using TensorFlow/Keras.

Architecture:

1. Input layer (32 × 32 × 3)
2. Rescaling layer (1/255)
3. Conv2D (32 filters, 3 × 3, ReLU)
4. MaxPooling2D (2 × 2)
5. Conv2D (32 filters, 3 × 3, ReLU)
6. MaxPooling2D (2 × 2)
7. Flatten
8. Dropout (0.5)
9. Dense layer (64 neurons, ReLU)
10. Dropout (0.5)
11. Output layer (1 neuron, Sigmoid)

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Input size | 32 × 32 × 3 |
| Batch size | 512 |
| Optimizer | Adam |
| Loss function | Binary Crossentropy |
| Epochs | 150 |
| Checkpoint | ModelCheckpoint |
| Selection metric | Validation Loss |

The best model is saved using `ModelCheckpoint` with `save_best_only=True` and `monitor='val_loss'`.

## Results

The trained model was evaluated on the separate test dataset.

| Metric | Result |
|---|---:|
| Test Accuracy | **95.0%** |
| Test Loss | **0.1327** |

The evaluation result shows that the CNN achieved 95% accuracy in distinguishing between real and AI-generated images on the test set.

## Training Visualization

The project also includes training and validation curves to monitor model performance.

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss

These curves help observe the model's learning behavior during training.

## Project Structure

```text
AI-Generated-Image-Detection/
│
├── AI_Generated_Image_Detection_CIFAKE.ipynb
│
├── results/
│   └── figures/
│
├── models/
│   └── convnet_from_scratch.keras
│
├── .gitignore
└── README.md
```

## Technologies

- Python
- TensorFlow
- Keras
- Kaggle API
- NumPy
- Matplotlib
- Pillow
- Google Colab
- CNN
- Deep Learning

## Installation and Usage

The project is designed to run in Google Colab.

1. Clone or download this repository.
2. Open the notebook in Google Colab.
3. Add your Kaggle credentials to Colab Secrets:
   - `KAGGLE_USERNAME`
   - `KAGGLE_KEY`
4. Enable access to the notebook secrets.
5. Run the notebook cells sequentially.
6. Download and prepare the dataset.
7. Train the CNN model.
8. Evaluate the model on the test dataset.

The dataset and trained model weights are not included in this repository.

## Future Improvements

- Add a confusion matrix.
- Calculate precision, recall, and F1-score.
- Compare the CNN with pretrained architectures such as ResNet50 and EfficientNet.
- Experiment with different image sizes and architectures.
- Build an interface for uploading images and predicting whether they are REAL or FAKE.

## Author

**Mohamed Naibi**

- GitHub: [@naibimohmed](https://github.com/naibimohmed)
- LinkedIn: [Mohamed Naibi](https://www.linkedin.com/in/mohamed-naibi-979664352/)
- Email: [naibi5555@gmail.com](mailto:naibi5555@gmail.com)

---

*This project was developed as a practical learning exercise in Computer Vision and Deep Learning.*
