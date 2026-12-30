import io
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from src.thyrocheck.predict import load_model, predict_with_cam
from src.thyrocheck.report import build_report

app = FastAPI(title="ThyroCheck AI")
model, classes = load_model("models/fibonaccinet.pt")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    r = predict_with_cam(model, classes, Image.open(io.BytesIO(await file.read())))
    return JSONResponse({k: r[k] for k in ("label", "confidence", "probabilities")})


@app.post("/report")
async def report(file: UploadFile = File(...)):
    r = predict_with_cam(model, classes, Image.open(io.BytesIO(await file.read())))
    return FileResponse(build_report(r, "reports/latest_report.pdf"), media_type="application/pdf")
