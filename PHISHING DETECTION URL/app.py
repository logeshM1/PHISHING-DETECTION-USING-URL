from flask import Flask, render_template, request, send_file
import joblib
import re

app = Flask(__name__)

model = joblib.load("model/phishing_model.pkl")
accuracy = joblib.load("model/accuracy.pkl")

history = []


def is_valid_url(url):
    pattern = re.compile(r'^(https?:\/\/)?([a-zA-Z0-9.-]+)(\.[a-zA-Z]{2,})')
    return re.match(pattern, url)


def extract_features(url):
    url_length = len(url)
    dots = url.count(".")
    hyphens = url.count("-")
    https = 1 if url.startswith("https") else 0
    digits = sum(c.isdigit() for c in url)

    features = [[url_length, dots, hyphens, https, digits]]

    feature_dict = {
        "url_length": url_length,
        "dots": dots,
        "hyphens": hyphens,
        "https": https,
        "digits": digits
    }

    return features, feature_dict


def explain_prediction(feature_dict):
    reasons = []

    if feature_dict["dots"] > 3:
        reasons.append("Too many dots in URL")

    if feature_dict["hyphens"] > 2:
        reasons.append("Too many hyphens")

    if feature_dict["https"] == 0:
        reasons.append("No HTTPS (not secure)")

    if feature_dict["digits"] > 5:
        reasons.append("Too many numbers in URL")

    if feature_dict["url_length"] > 50:
        reasons.append("URL is too long")

    if not reasons:
        reasons.append("URL appears normal")

    return reasons


@app.route("/")
def home():
    return render_template(
        "index.html",
        accuracy=round(accuracy * 100, 2),
        history=history
    )


@app.route("/predict", methods=["POST"])
def predict():
    url = request.form["url"]

    if not url.startswith("http"):
        url = "https://" + url

    if not is_valid_url(url):
        return render_template(
            "index.html",
            prediction_text="Invalid URL! Enter proper website.",
            accuracy=round(accuracy * 100, 2),
            history=history
        )

    features, feature_dict = extract_features(url)

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    confidence = round(max(probability) * 100, 2)

    if prediction == 1:
        result = "Phishing Website"
    else:
        result = "Legitimate Website"

    reasons = explain_prediction(feature_dict)

    history.append({
        "url": url,
        "result": result,
        "confidence": confidence,
        "reasons": reasons
    })

    return render_template(
        "index.html",
        prediction_text=result,
        confidence=confidence,
        accuracy=round(accuracy * 100, 2),
        history=history,
        reasons=reasons
    )


@app.route("/download")
def download():
    report = "Phishing Detection Report\n\n"

    for item in history:
        report += f"URL: {item['url']}\n"
        report += f"Result: {item['result']}\n"
        report += f"Confidence: {item['confidence']}%\n"
        report += "Reasons:\n"
        for reason in item["reasons"]:
            report += f" - {reason}\n"
        report += "------------------------\n"

    with open("report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    return send_file("report.txt", as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)