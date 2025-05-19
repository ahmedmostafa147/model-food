from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import os
import torch
import torchvision
import pandas as pd
from PIL import Image
from torchvision import transforms as T
import numpy as np
import io
from typing import Optional
import uvicorn
import requests

# Initialize FastAPI app
app = FastAPI(title="Fruit Detection API",
              description="API for detecting fruits and estimating their nutritional values")

# ⚙️ Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🍎 Enhanced Fruit Properties Database
FRUIT_PROPERTIES = {
    "apple": {
        "density": 0.85, 
        "calories": 52,
        "color": "red/green",
        "shape": "round",
        "volume_range": (150, 230)  # cm³
    },
    "banana": {
        "density": 0.94,
        "calories": 89,
        "color": "yellow",
        "shape": "curved",
        "volume_range": (100, 140)
    },
    "mango": {
        "density": 0.97,
        "calories": 60,
        "color": "orange/yellow",
        "shape": "oval",
        "volume_range": (300, 400)
    },
    "orange": {
        "density": 0.90,
        "calories": 47,
        "color": "orange",
        "shape": "round",
        "volume_range": (150, 210)
    },
    "raspberry": {
        "density": 1.03,
        "calories": 52,
        "color": "red",
        "shape": "cluster",
        "volume_range": (2, 4)
    },
    "strawberry": {
        "density": 1.03,
        "calories": 32,
        "color": "red",
        "shape": "heart",
        "volume_range": (12, 18)
    }
}

# Initialize model
MODEL_PATH = "fasterrcnn_fruit_model.pth"
model = None

def initialize_model(num_classes):
    """Initialize the Faster R-CNN model"""
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    
    # Replace the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    
    return model

def download_model(url, dest_path):
    """Download model from URL"""
    try:
        if not os.path.exists(dest_path):
            response = requests.get(url, stream=True)
            response.raise_for_status()  # Throw error for bad status codes
            with open(dest_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
    except requests.RequestException as e:
        raise Exception(f"Failed to download model from {url}: {str(e)}")

def load_model():
    """Load the trained model"""
    global model
    if model is None:
        num_classes = len(FRUIT_PROPERTIES) + 1
        model = initialize_model(num_classes)
        model_url = "https://drive.google.com/uc?export=download&id=15cko_-mSJQTi0SxMSRuYyPVqvaLOlhB0"  # Replace with actual URL
        download_model(model_url, MODEL_PATH)
        if not os.path.exists(MODEL_PATH):
            raise Exception(f"Model file not found at {MODEL_PATH}. Ensure the model URL is correct.")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
    return model

# Lifespan handler for startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events"""
    load_model()  # Load model on startup
    yield
    # Clear model on shutdown
    global model
    model = None

# Re-initialize app with lifespan
app = FastAPI(
    title="Fruit Detection API",
    description="API for detecting fruits and estimating their nutritional values",
    lifespan=lifespan
)

def preprocess_image(image_bytes):
    """Convert uploaded image to tensor"""
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return transform(image).unsqueeze(0).to(device)

def estimate_volume_from_image(image):
    """Estimate volume from image dimensions"""
    width, height = image.size
    
    # Multiple approximation methods
    spherical_vol = (4/3) * np.pi * ((width + height)/4)**3
    ellipsoid_vol = (4/3) * np.pi * (width/2) * (height/2) * ((width+height)/4)
    cube_vol = width * height * ((width + height)/2)
    
    return np.mean([spherical_vol, ellipsoid_vol, cube_vol])

def predict_fruit(image_tensor):
    """Run model prediction on image tensor"""
    model = load_model()
    with torch.no_grad():
        predictions = model(image_tensor)[0]
    
    if len(predictions['labels']) == 0:
        return None, 0.0
    
    best_idx = torch.argmax(predictions['scores']).item()
    label_idx = predictions['labels'][best_idx].item()
    confidence = predictions['scores'][best_idx].item()
    
    fruit = list(FRUIT_PROPERTIES.keys())[label_idx - 1]
    return fruit, float(confidence)

@app.get("/")
async def root():
    return {"message": "Fruit Detection API - Use /predict to detect fruits"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Endpoint for fruit detection from uploaded image"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image_tensor = preprocess_image(image_bytes)
        
        fruit, confidence = predict_fruit(image_tensor)
        if not fruit:
            return JSONResponse(
                content={"status": "error", "message": "No fruit detected"},
                status_code=400
            )
        
        # Estimate nutritional values
        pixel_volume = estimate_volume_from_image(image)
        properties = FRUIT_PROPERTIES[fruit]
        vol_min, vol_max = properties["volume_range"]
        avg_volume = (vol_min + vol_max) / 2
        size_ratio = pixel_volume / avg_volume
        estimated_volume = avg_volume * size_ratio
        estimated_weight = estimated_volume * properties["density"]
        estimated_calories = (estimated_weight / 100) * properties["calories"]
        
        return {
            "fruit": fruit,
            "confidence": round(confidence, 3),
            "estimated_volume_cm3": round(estimated_volume, 2),
            "estimated_weight_g": round(estimated_weight, 2),
            "estimated_calories_kcal": round(estimated_calories, 2),
            "visual_properties": {
                "color": properties["color"],
                "shape": properties["shape"]
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=10000)