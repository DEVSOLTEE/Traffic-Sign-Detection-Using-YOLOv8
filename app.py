from ultralytics import YOLO
import gradio as gr
import cv2

#  trained YOLO model
model = YOLO(r"D:\VeryfinalCap\weights\best.pt")

#  prediction function
def detect(image):
    # Perform detection
    results = model.predict(source=image)
    
    # Plot and convert
    annotated_img = results[0].plot()
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    return annotated_img

#  Gradio interface
demo = gr.Interface(
    fn=detect,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=gr.Image(type="numpy", label="Detected Image"),
    title="Traffic Sign Detection System",
    description="Upload an image to detect cars using your trained YOLOv8 model."
)

# Launch app
if __name__ == "__main__":
    demo.launch()
