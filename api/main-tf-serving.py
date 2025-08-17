from fastapi import FastAPI, UploadFile
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf
from keras.layers import TFSMLayer
import requests

app = FastAPI()

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
endpoint = 'http://localhost:8605/v1/models/potato_disease_model:predict'

# When no version specified, it automatically uses the latest version

@app.get("/ping")
async def ping():
    return "Hello world!!!"

def read_file_as_image(data) -> np.ndarray:
    """
    Reads an uploaded file as a PIL Image and converts it to a NumPy array,
    resizing, normalizing, and casting it to a float type.
    """
    # Open the image and resize it to the expected input shape (256, 256)
    image = Image.open(BytesIO(data)).resize((256, 256))
    
    # Convert PIL Image to a NumPy array with type float32
    image_array = np.array(image, dtype=np.float32)
    
    # Normalize pixel values to the range [0, 1]
    image_array = image_array / 255.0 
    
    return image_array

@app.post("/predict")
async def predict(file: UploadFile):
    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, 0)

    data = {
        "instances": img_batch.tolist()
    }
    
    response = requests.post(endpoint, json=data)
    # print(response)
    prediction = np.array(response.json()['predictions'][0])
    # print("predictions", predictions)
    

    predicted_class_index = np.argmax(prediction)
    predicted_class = CLASS_NAMES[predicted_class_index]
    confidence = np.max(prediction)
    
    return {
        'predicted_class': predicted_class,
        'confidence': float(confidence)
    }

if __name__ == '__main__':
    uvicorn.run(app, host='localhost', port=int('8000'))