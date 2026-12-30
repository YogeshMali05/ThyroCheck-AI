import io
from datetime import datetime
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DISCLAIMER = ("This report is produced by a research prototype and is NOT a medical diagnosis. "
              "It must be reviewed by a qualified clinician.")


def _img(arr, w=7 * cm):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    buf.seek(0)
    return RLImage(buf, width=w, height=w)


def build_report(result, out_path, patient_id="N/A"):
    s = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, title="ThyroCheck AI Report")
    els = [Paragraph("ThyroCheck AI - Diagnostic Support Report", s["Title"]),
           Paragraph(f"Patient ID: {patient_id} &nbsp;&nbsp; Date: {datetime.now():%Y-%m-%d %H:%M}", s["Normal"]),
           Spacer(1, 12),
           Paragraph(f"<b>Predicted class:</b> {result['label']} &nbsp; "
                     f"<b>Confidence:</b> {result['confidence']:.1%}", s["Heading3"]), Spacer(1, 6)]
    rows = [["Class", "Probability"]] + [[c, f"{p:.1%}"] for c, p in result["probabilities"].items()]
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
    els += [t, Spacer(1, 12),
            Table([[_img(result["original"]), _img(result["heatmap"])],
                   ["Ultrasound image", "Grad-CAM heatmap (regions driving the prediction)"]]),
            Spacer(1, 12), Paragraph(DISCLAIMER, s["Italic"])]
    doc.build(els)
    return out_path
