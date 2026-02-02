from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods=["GET","POST"])
def home():
    prediction = ""

    if request.method == "POST":
        text = request.form["text"]
        vec = vectorizer.transform([text])
        result = model.predict(vec)[0]
        prediction = "Positive 😊" if result==1 else "Negative 😞"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
