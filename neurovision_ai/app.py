"""Gradio demo for NeuroVision-AI."""

from __future__ import annotations

import gradio as gr

from inference import run_inference


def predict(image):
    result = run_inference(image, model_path="checkpoints/backbone_best.pth")
    return (
        f"{result['class']} ({result['confidence']:.1%})",
        f"{result['brain_age']:.1f} years",
        result["heatmap_path"],
    )


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath", label="Upload brain MRI (JPG/PNG)"),
    outputs=[
        gr.Text(label="Tumor classification"),
        gr.Text(label="Estimated brain age"),
        gr.Image(label="Grad-CAM explanation"),
    ],
    title="NeuroVision-AI",
    description=(
        "Multi-modal brain MRI diagnosis with explainability. Upload a brain MRI scan to get tumor "
        "classification, brain age estimate, and a Grad-CAM heatmap showing what the model looked at."
    ),
)


if __name__ == "__main__":
    demo.launch(share=True)
