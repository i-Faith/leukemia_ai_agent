import os
import io
import base64
import logging
import requests
import numpy as np
import gradio as gr
from PIL import Image
from dotenv import load_dotenv
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image

# Setup 
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Loading environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError(" GROQ_API_KEY not set in .env file")

# Loading the trained model
MODEL_PATH = "best_model.h5"
model = load_model(MODEL_PATH)
logger.info("Loaded trained leukemia model.")


from PIL import Image

def classify_image(img, query):
    try:
        # If input is a PIL Image, use it directly
        if isinstance(img, Image.Image):
            pil_img = img
        else:
            pil_img = Image.open(img)  # assume path

        pil_img = pil_img.resize((128, 128))
        img_array = keras_image.img_to_array(pil_img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)[0]
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)

        return predicted_class, confidence
    except Exception as e:
        logger.error(f"Classification error: {str(e)}")
        return None, None


def groq_reasoning(image, text_input=""):
    try:
        # Base prompt
        prompt = text_input if text_input else "Explain this leukemia prediction clearly. "

        # If image provided, just note it (don’t try to .save()
        if image is not None:
            prompt += "\nNote: An image was provided for additional context. "
            "Give the prediction and confidence level. And a bit of information in regards to that"
            "Do not try to answer if the picture given is not a blood slide."
            "Instead tell the individual that the iamge provided may not be a blood smear"

        response = requests.post(
            GROQ_API_URL,
            json={
                "model": "llama-3.3-70b-versatile", 
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 500
            },
            headers={
                "Authorization": f"Bearer {groq_api_key}",
                "Content-Type": "application/json"
            },
            timeout=30
        )

        if response.status_code != 200:
            logger.error(f"Groq API error: {response.text}")
            return f"Error: {response.text}"

        result = response.json()
        return result["choices"][0]["message"]["content"]

    except Exception as e:
        logger.error(f"Groq reasoning error: {str(e)}")
        return f"Error: {str(e)}"


def multimodal_agent(img, query=""):
 
    predicted_class, confidence = classify_image(img, query)
    if confidence < 0.60:  
        return "Not a valid blood smear", f"{confidence:.2f}", "The image does not look like a valid leukemia smear."
    if predicted_class is None:
        return "Error", "0.0", "Classification failed"

    class_labels = [
        'ALL TEST-20230225T082325Z-001',
        'AML TEST-20230225T082630Z-001',
        'CLL TEST-20230225T082851Z-001',
        'CML TEST-20230225T083148Z-001',
        'H TEST-20230225T083612Z-001'
    ]
    diagnosis = class_labels[predicted_class] if predicted_class < len(class_labels) else "Unknown"

    logger.info(f" Model Prediction: {diagnosis} ({confidence:.2f})")

    explanation = groq_reasoning(img, f"The model detected {diagnosis} with {confidence:.2f} confidence. Explain this clearly")

    return diagnosis, f"{confidence:.2f}", explanation


## Gradio UI with inline CSS for modern dark theme
custom_css = """
body, .gradio-container {
    background: ##FFDEAD !important;
}
h1, .gradio-container h1 {
    color: #ffff !important;
}
.gr-button {
    background: linear-gradient(90deg, #43bccd 0%, #197278 100%) !important;
    color: #ffff !important;
    border-radius: 10px !important;
    box-shadow: 0 2px 8px #0a2540;
}
.gr-textbox input, .gr-textbox textarea, .gr-input, .gr-output {
    background: #e6f0fa !important;
    color: #16213e !important;
    border: 2px solid #43bccd !important;
    border-radius: 8px !important;
    box-shadow: 0 1px 6px #0a2540;
}
.gr-textbox label, .gr-textbox .label, .gradio-container label, .gradio-container .label {
    color: #43bccd !important;
}
"""

with gr.Blocks() as demo:
    gr.HTML("""
    <div style='text-align:center; margin-top: 20px; margin-bottom: 10px;'>
        <h1 style='letter-spacing:2px; font-size:3em; font-weight:bold; color:#fff;'>LEUKEMIA CLASSIFICATION AGENT</h1>
    </div>
    """)
    gr.Markdown(
        "> **Disclaimer:** This tool is for educational/demonstration purposes only. "
        "It may misclassify images, especially if they are not blood smear slides. "
        "It should **not** be used as a substitute for professional medical advice, "
        "diagnosis, or treatment."
    )
    gr.Markdown("")  # Spacer

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload Blood Smear Image")
        text_input = gr.Textbox(
            label="Optional Query",
            placeholder="Ask something about the image"
        )

    with gr.Row():
        diagnosis_output = gr.Textbox(label="Predicted Diagnosis", interactive=False)
        confidence_output = gr.Textbox(label="Confidence", interactive=False)

    explanation_output = gr.Textbox(
        label="Groq Explanation",
        lines=6,
        interactive=False
    )

    run_btn = gr.Button("Analyze")

    run_btn.click(
        fn=multimodal_agent,
        inputs=[image_input, text_input],
        outputs=[diagnosis_output, confidence_output, explanation_output]
    )


#  Run 
if __name__ == "__main__":
    test_image = Image.open("Image4.jpg")
    result = multimodal_agent(test_image, "What type of leukemia is this?")
    print("\n=== Leukemia Agent Result ===")
    print(result)

    #Laumnching
demo.launch(share=True)
