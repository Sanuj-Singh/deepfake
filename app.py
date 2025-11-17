import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import random

# --- 1. Setting up the main page config ---
st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="👤",  # Icon from your screenshot
    layout="centered",
    initial_sidebar_state="auto",
)

# --- 2. Injecting Professional CSS ---
st.markdown("""
    <style>
    /* Using a clean, professional sans-serif font */
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;600;700&display=swap');
    
    body {
        font-family: 'Roboto', sans-serif;
        color: #E0E0E0; /* Light text for dark mode */
    }

    /* Main app container styling */
    [data-testid="stAppViewContainer"] {
        background-color: #1E1E1E; /* Dark background */
    }
    
    /* Dark Top Header Bar (Unchanged, already dark) */
    [data-testid="stHeader"] {
        background-color: #262730;
        box-shadow: 0 2px 4px 0 rgba(0,0,0,0.1);
    }
    [data-testid="stHeader"] [data-testid="stMarkdownContainer"] p {
        color: #FFFFFF;
        font-weight: 600;
        font-size: 1.1rem;
    }

    /* Main content card styling */
    [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] {
         background-color: #2D2D2D; /* Dark card background */
         border-radius: 10px;
         padding: 2rem;
         box-shadow: 0 4px 12px 0 rgba(0,0,0,0.05);
         border: 1px solid #444; /* Subtle border for card */
    }

    /* Styling the title inside the card */
    h1 {
        font-family: 'Roboto', sans-serif;
        font-weight: 700;
        color: #FFFFFF; /* White text */
        text-align: left;
    }
    
    /* Main app text */
    [data-testid="stMarkdownContainer"] p {
        color: #E0E0E0; /* Light gray text */
    }

    /* Styling the file uploader to match screenshot */
    [data-testid="stFileUploader"] > div {
        border: 2px dashed #4A90E2; /* Dark-mode friendly blue */
        background-color: #3A3A3A; /* Dark uploader background */
        border-radius: 8px;
        padding: 1.5rem;
    }
    /* The uploader label text ("Click to upload...") */
    [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] {
        text-align: center;
        display: block;
        width: 100%;
        line-height: 1.6;
        color: #B0B0B0; /* Light gray text for uploader */
        font-size: 1rem;
        font-weight: 400;
    }
    /* Center the "Browse files" button */
    [data-testid="stFileUploader"] button {
         margin: 0 auto;
         display: block;
    }
    /* Container for label and button */
    [data-testid="stFileUploader"] > div > div {
        display: flex;
        flex-direction: column;
        align-items: center;
    }


    /* Styling the main "Detect" button (Primary) - Unchanged */
    button[data-testid="stButton-primary"] {
        width: 100%;
        height: 3rem;
        border: none;
        border-radius: 8px;
        background-color: #1C64F2; /* Professional blue */
        color: white;
        font-size: 16px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    button[data-testid="stButton-primary"]:hover {
        background-color: #0050D1; /* Darker on hover */
        box-shadow: 0 4px 12px 0 rgba(0,0,0,0.1);
    }
    
    /* Styling the secondary "Delete Photo" button */
    button[data-testid="stButton-secondary"] {
        width: 100%;
        height: 3rem;
        font-size: 16px;
        font-weight: 600;
        background-color: #4A2727; /* Dark red background */
        color: #F48A8A; /* Light red text */
        border: 1px solid #7A3E3E; /* Dark red border */
        transition: all 0.3s ease;
    }
    button[data-testid="stButton-secondary"]:hover {
        background-color: #5C0000; /* Darker red on hover */
        color: #FDEEEE;
    }
    button[data-testid="stButton-secondary"]:focus {
        box-shadow: 0 0 0 3px rgba(122, 62, 62, 0.5);
    }

    /* Styling the result boxes (Alerts) */
    [data-testid="stAlert"] {
        border-radius: 8px;
        font-size: 1.05rem;
        text-align: center;
        padding-top: 1.25rem;
        padding-bottom: 1.25rem;
    }
    
    /* Success box */
    [data-testid="stSuccess"] {
        background-color: #1A3B2A; /* Dark green */
        color: #9AE6B4; /* Light green text */
        border: 1px solid #006D3D;
    }
    
    /* Error box */
    [data-testid="stError"] {
        background-color: #4A2727; /* Dark red */
        color: #F48A8A; /* Light red text */
        border: 1px solid #7A3E3E;
    }
    
    </style>
    """, unsafe_allow_html=True)

# --- 3. Defining the model and transforms ---
# (This section is unchanged)

# Define the model structure
model = models.resnet18(weights=None)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

# Load the saved weights
try:
    model.load_state_dict(torch.load("best_model.pth", map_location=torch.device('cpu')))
except FileNotFoundError:
    st.error("Model file 'best_model.pth' not found. Make sure it's in the same folder as app.py.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model. Make sure 'best_model.pth' isn't corrupted. Details: {e}")
    st.stop()

# Set model to evaluation mode
model.eval()

# Image transforms
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Class names
class_names = ['Fake', 'Real']

# --- 4. The main prediction function ---
# (This section is unchanged)
def predict(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    except Exception as e:
        st.error(f"Couldn't read the image. Is it a valid file? Error: {e}")
        return None, None

    image_tensor = val_transforms(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)

        predicted_class = class_names[predicted.item()]
        confidence = probabilities[0][predicted.item()].item()

        return predicted_class, confidence

# --- 5. Streamlit App UI with State Management ---

# --- State Management Initialization ---
if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = str(random.randint(1, 1000))
if 'image_bytes' not in st.session_state:
    st.session_state.image_bytes = None
if 'result' not in st.session_state:
    st.session_state.result = None

# --- Callback Functions ---
def process_image():
    """Called when a new file is uploaded."""
    if st.session_state.uploader_key in st.session_state:
        uploaded_file = st.session_state[st.session_state.uploader_key]
        if uploaded_file is not None:
            st.session_state.image_bytes = uploaded_file.getvalue()
            st.session_state.result = None # Clear old result

def clear_image():
    """Called when the 'Delete' button is clicked."""
    st.session_state.image_bytes = None
    st.session_state.result = None
    st.session_state.uploader_key = str(random.randint(1, 1000))


# --- UI Layout ---

# Title and Subtitle (inside the white card)
st.title("👤 Deepfake Detector")
st.write("Spot AI-generated images. Upload a picture to see if it's real or fake.")

# This part only runs if NO file has been uploaded
if st.session_state.image_bytes is None:
    # Show the file uploader
    uploaded_file = st.file_uploader(
        "⬆️\n\nClick to upload or drag and drop\nPNG, JPG, JPEG up to 10MB",
        type=["jpg", "jpeg", "png"],
        key=st.session_state.uploader_key,
        on_change=process_image
    )

# This part only runs if a file IS uploaded
if st.session_state.image_bytes is not None:
    
    # Show the image they uploaded
    st.image(st.session_state.image_bytes, caption="Your uploaded image", use_container_width=True)

    # --- Buttons ---
    col1, col2 = st.columns([2, 1]) # 2:1 ratio for buttons
    
    with col1:
        # The "Detect" button
        if st.button("Detect", type="primary", use_container_width=True):
            with st.spinner("🧠 Analyzing the pixels..."):
                predicted_class, confidence = predict(st.session_state.image_bytes)
                if predicted_class:
                    st.session_state.result = (predicted_class, confidence)

    with col2:
        # The "Delete Photo" button
        st.button("🗑️ Delete Photo", on_click=clear_image, use_container_width=True)

    # --- Show the result (if it exists in state) ---
    if st.session_state.result is not None:
        predicted_class, confidence = st.session_state.result
        if predicted_class == "Real":
            st.success(f"This looks **REAL** (Confidence: {confidence:.1%})")
        else:
            st.error(f"This looks **FAKE** (Confidence: {confidence:.1%})")