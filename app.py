from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import transforms
from PIL import Image, ImageOps
import io
import pickle
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI(title="MNIST CNN API")

app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
)
# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained model
with open("cnn_mnist_model.pkl", "rb") as f:
    saved_data = pickle.load(f)

model = saved_data["model_structure"]
model.load_state_dict(saved_data["model_state_dict"])
model.to(device)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

@app.get("/")
def home():
    return {"message": "MNIST CNN API is running"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("L")
        image = ImageOps.invert(image)
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(image)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        return JSONResponse(content={
            "prediction": int(predicted.item()),
            "confidence": float(confidence.item())
        })

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

