import os
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from dotenv import load_dotenv
from utils.face_verify import save_temp_image, verify_faces, cleanup

load_dotenv()

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_FILE_SIZE_MB", 5)) * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# Route to host your HTML Swagger UI directly
@app.route("/docs", methods=["GET"])
def docs():
    # Read the swagger.html file contents or paste the string directly here:
    with open("swagger.html", "r") as f:
        html_content = f.read()
    return render_template_string(html_content)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/verify", methods=["POST"])
def verify():
    if "image1" not in request.files or "image2" not in request.files:
        return jsonify({"error": "Both image1 and image2 are required."}), 400

    img1 = request.files["image1"]
    img2 = request.files["image2"]

    if not allowed_file(img1.filename) or not allowed_file(img2.filename):
        return jsonify({"error": "Only JPG, PNG, WEBP files are allowed."}), 400

    img1_path = save_temp_image(img1)
    img2_path = save_temp_image(img2)

    try:
        result = verify_faces(img1_path, img2_path)
    finally:
        cleanup([img1_path, img2_path])

    status = 200 if result["error"] is None else 422
    return jsonify(result), status


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5001))
    app.run(debug=True, port=port)