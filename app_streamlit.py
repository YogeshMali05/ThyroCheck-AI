import tempfile
import streamlit as st
from PIL import Image
from src.thyrocheck.predict import load_model, predict_with_cam
from src.thyrocheck.report import build_report

st.title("ThyroCheck AI")
st.caption("Research prototype - not a medical diagnosis.")
model, classes = load_model("models/fibonaccinet.pt")
f = st.file_uploader("Upload thyroid ultrasound image", type=["png", "jpg", "jpeg"])
if f:
    res = predict_with_cam(model, classes, Image.open(f))
    st.subheader(f"{res['label']} ({res['confidence']:.1%})")
    c1, c2 = st.columns(2)
    c1.image(res["original"], caption="Ultrasound"); c2.image(res["heatmap"], caption="Grad-CAM")
    with tempfile.NamedTemporaryFile(suffix=".pdf") as t:
        build_report(res, t.name)
        st.download_button("Download PDF report", open(t.name, "rb").read(), "thyrocheck_report.pdf")
