import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

# --- Setting up the main page config ---
st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🤖",  # A fun emoji
    layout="centered",  # Keep it centered, looks cleaner
    initial_sidebar_state="auto",
)

# --- Injecting some custom CSS to make it look decent ---
# Streamlit is kinda plain, so this spices it up.
st.markdown("""
    <style>
    /* Using a standard Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;700&display=swap');
    [data-testid="stAppViewContainer"] {
        background-color: #9DF19D; 
    }
    body {
        font-family: 'Roboto', sans-serif;
    }

    /* Styling the title */
    h1 {
        font-family: 'Roboto', sans-serif;
        font-weight: 700;
        color: #050001; /* Nice blue color */
        text-align: center;
    }

    /* Making the file uploader box stand out */
    .stFileUploader > div {
        border: 2px dashed #050001;
        background-color: #f8fbff;
        border-radius: 10px;
    }
    .stFileUploader > div > div > span {
        color: #050001;
    }

    /* Styling the main button */
    .stButton > button {
        width: 100%;
        height: 3rem;
        border: none;
        border-radius: 10px;
        background-color: #050001;
        color: white;
        font-size: 18px;
        font-weight: 700;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #1565C0; /* Darker on hover */
        box-shadow: 0 4px 12px 0 rgba(0,0,0,0.1);
    }

    /* Styling the green/red result boxes */
    .stAlert {
        border-radius: 10px;
        font-size: 1.1rem;
        text-align: center;
    }
    .stAlert[data-baseweb="alert"] > div > div {
        font-size: 1.2rem;
        font-weight: 700;
    }

    </style>
    """, unsafe_allow_html=True)

# --- Defining the model ---
# Need to build the *exact* same model structure we used for training
model = models.resnet18(weights=None)  # Not loading pretrained weights, just the structure
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)  # Swap the last layer for our 2 classes (Real/Fake)

# --- Loading our saved weights ---
# This loads the best_model.pth file we got from the Colab notebook.
try:
    # map_location='cpu' is important so it runs on any machine, even without a GPU
    model.load_state_dict(torch.load("best_model.pth", map_location=torch.device('cpu')))
except FileNotFoundError:
    st.error("Model file 'best_model.pth' not found. Make sure it's in the same folder as app.py.")
    st.stop()  # Stop the app if the model isn't there
except Exception as e:
    st.error(f"Error loading model. Make sure 'best_model.pth' isn't corrupted. Details: {e}")
    st.stop()

# IMPORTANT: Put model in evaluation mode. This turns off stuff like dropout.
model.eval()

# --- Image transforms ---
# These MUST match the validation transforms from the training notebook
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- Our class names ---
class_names = ['Fake', 'Real']  # 0 = Fake, 1 = Real


# --- The main prediction function ---
# This function takes the uploaded image, processes it, and returns the prediction
def predict(image_bytes):
    try:
        # Open the image from bytes
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    except Exception as e:
        st.error(f"Couldn't read the image. Is it a valid file? Error: {e}")
        return None, None

    # Apply the transforms and add a batch dimension (for the model)
    image_tensor = val_transforms(image).unsqueeze(0)

    # Run the model
    with torch.no_grad():  # No need to calculate gradients, we're just predicting
        outputs = model(image_tensor)
        # Apply softmax to get probabilities
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        # Get the highest probability class
        _, predicted = torch.max(outputs, 1)

        predicted_class = class_names[predicted.item()]
        confidence = probabilities[0][predicted.item()].item()

        return predicted_class, confidence


# --- Streamlit App UI (The Frontend part) ---

st.title("🤖 Deepfake Detector")
st.write("Spot AI-generated images. Upload a pic and see if it's real or fake!")

# Simple instructions
st.info("ℹ️ **How it works:** Upload a JPG or PNG, then hit 'Detect'.")

# The file uploader box
uploaded_file = st.file_uploader("Drag and drop your image here", type=["jpg", "jpeg", "png"])

# This part only runs if a file has been uploaded
if uploaded_file is not None:
    # Get the image data
    image_bytes = uploaded_file.getvalue()

    # Show the image they uploaded
    st.image(image_bytes, caption="Your uploaded image", use_container_width=True)

    # The "Detect" button
    if st.button("Detect"):
        # Show a "thinking" spinner while the model runs
        with st.spinner("🧠 Analyzing the pixels... (this can take a sec)"):
            predicted_class, confidence = predict(image_bytes)

            # Show the result
            if predicted_class == "Real":
                st.success(f"This looks **REAL** (Confidence: {confidence:.1%})")
            else:
                st.error(f"This looks **FAKE** (Confidence: {confidence:.1%})")

