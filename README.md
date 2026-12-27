# 🍓 Fruit Calorie Model

> Training notebook and first API for detecting fruit and estimating calories from one photo.

**Archived.** The current API and the training notebook are in [food-model-](https://github.com/ahmedmostafa147/food-model-).

## What it does
- Faster R-CNN detection
- Nutrition data for apple, banana, mango, orange, raspberry and strawberry
- Estimates volume, then weight, then calories
- Training in `model.ipynb`, API in `fast.py` (`POST /predict`)

## Built with
Python · PyTorch / torchvision · FastAPI

## Run it
```bash
pip install -r requirements.txt
uvicorn fast:app --reload
```

The API needs the trained weights file `fasterrcnn_fruit_model.pth`, which the notebook produces.

---
Built by [Ahmed Mustafa](https://github.com/ahmedmostafa147)
