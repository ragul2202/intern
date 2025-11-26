import os
import time
from flask import current_app

# optional backends
try:
    import pdfkit
    PDFKIT_AVAILABLE = True
except Exception:
    pdfkit = None
    PDFKIT_AVAILABLE = False

try:
    from jinja2 import Environment, FileSystemLoader
    JINJA_AVAILABLE = True
except Exception:
    JINJA_AVAILABLE = False

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

def ensure_reports_dir():
    pdf_dir = os.path.join(current_app.root_path, "static", "reports")
    os.makedirs(pdf_dir, exist_ok=True)
    return pdf_dir

def _save_text_pdf_with_reportlab(out_path, title, lines):
    c = canvas.Canvas(out_path, pagesize=letter)
    width, height = letter
    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, y, title)
    y -= 30
    c.setFont("Helvetica", 10)
    for line in lines:
        if y < 60:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 10)
        c.drawString(40, y, str(line))
        y -= 14
    c.save()

def generate_report(prediction: dict, template_name: str = "report.html", filename: str = "report.pdf"):
    """
    Render prediction dict into a PDF saved at static/reports/<filename>.
    prediction must be a dict with keys: label, prob, features (dict), shap_image (optional).
    Returns absolute path to saved PDF.
    """
    reports_dir = ensure_reports_dir()
    out_path = os.path.join(reports_dir, filename)

    # HTML -> PDF path via pdfkit (wkhtmltopdf)
    if PDFKIT_AVAILABLE and JINJA_AVAILABLE:
        try:
            templates_dir = os.path.join(current_app.root_path, "templates")
            env = Environment(loader=FileSystemLoader(templates_dir))
            tpl = env.get_template(template_name)
            html = tpl.render(prediction=prediction, generated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            options = {"enable-local-file-access": None}
            wkpath = os.environ.get("WKHTMLTOPDF_PATH")
            if wkpath and os.path.exists(wkpath):
                config = pdfkit.configuration(wkhtmltopdf=wkpath)
                pdf_bytes = pdfkit.from_string(html, False, options=options, configuration=config)
            else:
                pdf_bytes = pdfkit.from_string(html, False, options=options)
            with open(out_path, "wb") as f:
                f.write(pdf_bytes)
            return out_path
        except Exception:
            # fall back to other methods
            pass

    # If Jinja available but pdfkit not, save HTML (debug) then fall back to text PDF
    if JINJA_AVAILABLE and not PDFKIT_AVAILABLE:
        try:
            templates_dir = os.path.join(current_app.root_path, "templates")
            env = Environment(loader=FileSystemLoader(templates_dir))
            tpl = env.get_template(template_name)
            html = tpl.render(prediction=prediction, generated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            with open(os.path.join(reports_dir, filename.replace(".pdf", ".html")), "w", encoding="utf-8") as f:
                f.write(html)
        except Exception:
            pass

    # ReportLab text fallback
    if REPORTLAB_AVAILABLE:
        lines = [
            f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"Label: {prediction.get('label')}",
            f"Probability: {prediction.get('prob')}",
            "",
            "Feature values:",
        ]
        features = prediction.get("features") or {}
        for k, v in features.items():
            lines.append(f"{k}: {v}")
        _save_text_pdf_with_reportlab(out_path, "Ransomware Prediction Report", lines)
        return out_path

    raise RuntimeError(
        "No PDF backend available. Install pdfkit + wkhtmltopdf (recommended) or reportlab.\n"
        "pip install pdfkit\n"
        "Download wkhtmltopdf: https://wkhtmltopdf.org/downloads.html\n"
        "Or install reportlab: pip install reportlab"
    )