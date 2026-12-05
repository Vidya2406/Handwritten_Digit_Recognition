import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

st.set_page_config(page_title="Handwritten Digit Recognizer", layout="centered")

st.title("📝 Handwritten Digit Recognizer")
st.write("Upload an image containing a single handwritten digit, and the trained CNN will predict it!")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('handwritten_digit_model.keras')

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}. Make sure 'handwritten_digit_model.keras' exists in the same directory.")
    st.stop()

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    # Process image
    img_array = np.array(image)
    
    # Convert to grayscale if it is RGB/RGBA
    if len(img_array.shape) == 3:
        if img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2GRAY)
        else:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Preprocess (Apply OTSU thresholding and centering like in the notebook)
    _, thresh = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        digit = thresh[y:y+h, x:x+w]
        
        scale = 20 / max(w, h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        canvas = np.zeros((28, 28), dtype=np.uint8)
        x_offset = (28 - new_w) // 2
        y_offset = (28 - new_h) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        processed_image = canvas / 255.0
        processed_image = processed_image.reshape(1, 28, 28, 1)
        
        # Run prediction
        prediction = model.predict(processed_image)
        predicted_digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        st.write("--- ")
        st.subheader(f"🎯 Prediction: {predicted_digit}")
        st.progress(float(confidence / 100))
        st.write(f"**Confidence:** {confidence:.2f}%")
        
        # Optional: display prediction probability chart
        st.bar_chart(prediction[0])
    else:
        st.warning("Could not segment any digit contours from the image. Please try another image with a clear background.")
