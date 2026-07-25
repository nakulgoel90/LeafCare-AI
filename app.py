from flask import Flask, render_template, request
import os

from predict import predict_disease

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("upload.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No Image Uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "No Image Selected"

    image_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)

    file.save(image_path)

    result = predict_disease(image_path)

    return render_template(
        "result.html",
        image=image_path,
        disease=result["Disease"],
        confidence=result["Confidence"],
        description=result["Description"],
        symptoms=result["Symptoms"],
        prevention=result["Prevention"]
    )


if __name__ == "__main__":
    app.run(debug=True)