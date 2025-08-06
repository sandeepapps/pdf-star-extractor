from flask import Flask, request, jsonify
import fitz  # PyMuPDF
import cv2
import numpy as np
import io
from PIL import Image

app = Flask(__name__)

# Load star templates
filled_star = cv2.imread('filled_star.png', 0)
empty_star = cv2.imread('empty_star.png', 0)

def match_stars(region_gray, template, threshold=0.8):
    result = cv2.matchTemplate(region_gray, template, cv2.TM_CCOEFF_NORMED)
    locations = np.where(result >= threshold)
    matched = set()
    for pt in zip(*locations[::-1]):
        x, y = pt
        matched.add((x // 10, y // 10))  # Cluster matches
    return len(matched)

@app.route("/extract-stars", methods=["POST"])
def extract_stars():
    file = request.files['file']
    pdf_bytes = file.read()

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    ratings = []
    sections = ["Delivery", "Quality", "Support", "Packing", "Overall"]

    for page in doc:
        pix = page.get_pixmap(dpi=150)
        img_pil = Image.open(io.BytesIO(pix.tobytes("png")))
        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        gray_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        for section in sections:
            rects = page.search_for(section)
            for rect in rects:
                x0 = int(rect.x1) + 10
                y0 = int(rect.y0) - 5
                x1 = x0 + 150
                y1 = y0 + 30
                crop = gray_img[y0:y1, x0:x1]
                if crop.size == 0: continue

                filled = match_stars(crop, filled_star)
                empty = match_stars(crop, empty_star)
                rating = min(filled, 5)

                ratings.append({ "section": section, "rating": rating })

    return jsonify(ratings)
