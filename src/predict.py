"""Run inference with a trained CIFAKE CNN model."""

import argparse
import numpy as np
from tensorflow import keras
from tensorflow.keras.utils import load_img, img_to_array


def predict_image(model_path: str, image_path: str) -> tuple[str, float]:
    model = keras.models.load_model(model_path)
    image = load_img(image_path, target_size=(32, 32))
    image_array = img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    # Directory class order: FAKE=0, REAL=1.
    real_probability = float(model.predict(image_array, verbose=0)[0][0])

    if real_probability >= 0.5:
        return "REAL", real_probability

    return "FAKE", 1.0 - real_probability


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify an image as REAL or FAKE.")
    parser.add_argument("image", help="Path to the image to classify.")
    parser.add_argument(
        "--model",
        default="models/convnet_from_scratch.keras",
        help="Path to the trained Keras model.",
    )
    args = parser.parse_args()

    label, confidence = predict_image(args.model, args.image)
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
