"""
Build a PyTorch model that can be used for image recognition using fastapi. The model should be trained on a dataset of images and should be able to classify images into different categories. The model should be implemented in Python and should use the PyTorch library.
"""
import io
import json
from torchvision import models
import torchvision.transforms as transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile
import uvicorn
app = FastAPI()
# Load the pre-trained model
model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
model.eval()
# Define the image transformations
imagenet_classes = json.load(open('imagenet_classes.json'))

def transform_image(image_bytes):
    my_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    image = Image.open(io.BytesIO(image_bytes))
    return my_transforms(image).unsqueeze(0)

def get_prediction(image_bytes):
    tensor = transform_image(image_bytes=image_bytes)
    outputs = model.forward(tensor)
    _, y_hat = outputs.max(1)
    predicted_idx = str(y_hat.item())
    return imagenet_classes[predicted_idx]

@app.get("/")
def index():
    return {"message": "Welcome to the Image Recognition API!"}

@app.post("/files/")
async def create_file(file: bytes = File()):
    return {"filename": file.filename}

@app.post("/uploadfile/")
async def create_upload_file(file: UploadFile):
    return {"filename": file.filename}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    print(len(image_bytes))
    class_id, class_name = get_prediction(image_bytes=image_bytes)
    return {"class_id": class_id, "class_name": class_name}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)