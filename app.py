import numpy as np
import cv2
from google import genai
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

app.add_middleware(CORSMiddleware, allow_origins=["*"])

# Load model
print("Loading model...")
model = load_model("plant_disease_model.keras")
class_names = np.load("class_names.npy", allow_pickle=True).tolist()
print(f"Model loaded! Classes: {class_names}")

# Setup Gemini (new package)
import os

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
@app.get("/")
def root():
    return {"status": "Plant Doctor API is running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # 1. Read image
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        return {"error": "Could not read image. Please try again."}

    # 2. Preprocess
    image_resized = cv2.resize(image, (224, 224))
    image_normalized = image_resized.astype("float32") / 255.0
    image_input = np.expand_dims(image_normalized, axis=0)

    # 3. Run model
    predictions = model.predict(image_input)
    predicted_index = np.argmax(predictions[0])
    disease_name = class_names[predicted_index]
    confidence = float(predictions[0][predicted_index]) * 100

    # 4. Ask Gemini
    prompt = f"""
A plant leaf has been diagnosed with: {disease_name}
Confidence: {confidence:.1f}%

Please provide:

1. 🌿 What is this disease?
   (Short description in 2-3 sentences)

2. ⚠️ Symptoms to look for:
   (List 3-4 main symptoms)

3. 💊 Recommended treatments and medicines:
   - List suitable fungicides, bactericides, insecticides, or organic treatments (depending on the disease).
   - Mention the active ingredient when possible.
   - Explain when each treatment should be used.
   - Include important safety precautions.

4. 🔧 How to treat it:
   (Step-by-step treatment instructions for a home gardener)

5. 🛡️ How to prevent it in the future:
   (2-3 prevention tips)

Important:
- If the disease is fungal, recommend appropriate fungicides.
- If the disease is bacterial, recommend appropriate bactericides.
- If the disease is caused by insects or pests, recommend suitable insecticides or biological controls.
- If there is no effective chemical treatment, clearly state this.
- Keep recommendations general and avoid region-specific brand names unless widely known.
- Keep the language simple and practical for a home gardener.

Keep the language simple and practical for a home gardener.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        treatment = response.text
    except Exception as e:
        treatment = f"Could not get treatment advice. Error: {str(e)}"

    return {
        "disease": disease_name,
        "confidence": f"{confidence:.1f}%",
        "treatment": treatment
    }