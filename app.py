from flask import Flask, render_template, request
import os
from utils import predict_image

app = Flask(__name__)

UPLOAD_FOLDER = "../static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        label = predict_image(filepath)

        return render_template("index.html", label=label, img=filepath)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)