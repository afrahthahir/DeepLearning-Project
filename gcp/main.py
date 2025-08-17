import os
import io
import tempfile
import numpy as np
import tensorflow as tf
from google.cloud import storage


BUCKET_NAME = "potato-model-bucket-1"
MODEL_BLOB_NAME = "models/potato_model.h5"
SOURCE_BLOB_NAME = "/tmp/potato_model.h5"
model = None  # Cached after first load


def load_model():
    """Load the TensorFlow model from GCP Storage if not already loaded."""
    global model
    if model is None:
        storage_client = storage.Client()
        bucket = storage_client.bucket(BUCKET_NAME)
        blob = bucket.blob(MODEL_BLOB_NAME)
        blob.download_to_filename(SOURCE_BLOB_NAME)

        model = tf.keras.models.load_model(SOURCE_BLOB_NAME)
    return model


def predict(request):
    """Google Cloud Function entry point (no Flask)."""
    try:
        # CORS preflight
        if request.method == "OPTIONS":
            return (
                "",
                204,
                {
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "POST, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type",
                    "Access-Control-Max-Age": "3600",
                },
            )

        headers = {"Access-Control-Allow-Origin": "*"}

        if 'file' not in request.files:
            return {"error": "No file uploaded"}, 400, headers

        file = request.files['file']

        # Load image directly from memory
        img = tf.keras.utils.load_img(io.BytesIO(file.read()), target_size=(256, 256))
        img_array = tf.keras.utils.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        model_instance = load_model()
        predictions = model_instance.predict(img_array)
        class_names = ["Early Blight", "Late Blight", "Healthy"]
        result = class_names[np.argmax(predictions[0])]
        confidence = round(100 * np.max(predictions[0]), 2)

        return {"class": result, "confidence": confidence}, 200, headers

    except Exception as e:
        return {"error": str(e)}, 500, {"Access-Control-Allow-Origin": "*"}
