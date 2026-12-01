import numpy as np
import gradio as gr
import keras
from PIL import Image

IMG_SIZE = 128
model = keras.models.load_model("pneumonia_cnn.keras")

DISCLAIMER = ("⚠️ **Disclaimer:** This application is for academic and research use only. "
              "It is NOT a medical diagnostic tool and must not be used to diagnose, treat or guide medical decisions.")

def classify(img):
    if img is None:
        return None, "Please upload a chest X-ray image first."
    x = np.asarray(img.convert("L").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)[np.newaxis, ..., np.newaxis]
    p = float(model.predict(x, verbose=0)[0][0])          # probability of Pneumonia
    label = "Pneumonia" if p >= 0.5 else "Normal"
    return {"Normal": 1 - p, "Pneumonia": p}, f"### Predicted category: **{label}**"

with gr.Blocks(title="Pneumonia Classification - Custom CNN") as demo:
    gr.Markdown("# 🫁 Pneumonia Classification Using a Customized CNN")
    gr.Markdown("Upload a chest X-ray image (JPG, JPEG or PNG). A CNN trained from scratch on a limited "
                "chest X-ray dataset classifies it as **Normal** or **Pneumonia** and shows class-wise probabilities.")
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", label="Upload chest X-ray (JPG / JPEG / PNG) – preview",
                                sources=["upload"], height=320)
            with gr.Row():
                classify_btn = gr.Button("Classify Image", variant="primary")
                clear_btn = gr.ClearButton(value="Reset / Clear")
        with gr.Column():
            prediction = gr.Markdown()
            probs = gr.Label(label="Class-wise probability scores", num_top_classes=2)
    gr.Markdown(DISCLAIMER)

    classify_btn.click(classify, inputs=image_in, outputs=[probs, prediction])
    clear_btn.add([image_in, probs, prediction])

if __name__ == "__main__":
    demo.launch()
