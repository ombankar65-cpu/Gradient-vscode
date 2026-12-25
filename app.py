import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "gradient.pkl"), "rb") as f:
    model = pickle.load(f)

# Change these to what 0 and 1 mean in your target column
CLASS_LABELS = {0: "Class 0", 1: "Class 1"}

# Dropdowns: (value sent to the model, text shown).
# These must match the encoding used in your training notebook.
SELECTS = {
    "Gender": [(0, "Female"), (1, "Male")],
    "ParentalSupport": [(0, "High"), (1, "Low"), (2, "Medium")],
}

# Number inputs: name -> (label, min, max, step, default)
NUMBERS = {
    "AttendanceRate": ("Attendance rate", 0, 100, "any", 85),
    "StudyHoursPerWeek": ("Study hours per week", 0, 80, "any", 18),
    "PreviousGrade": ("Previous grade", 0, 100, "any", 75),
    "ExtracurricularActivities": ("Extracurricular activities", 0, 3, 1, 1),
    "FinalGrade": ("Final grade", 0, 100, "any", 78),
    "Study Hours": ("Study hours (second column)", -5, 10, "any", 2),
    "Attendance (%)": ("Attendance % (second column)", 0, 100, "any", 75),
}

FEATURES = list(model.feature_names_in_)

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student prediction</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, sans-serif; background: #eef2f0; color: #17261f; }
  header { background: #1f4d3a; color: #fff; padding: 28px 16px; }
  header div, main { max-width: 760px; margin: 0 auto; }
  h1 { margin: 0 0 4px; font-size: 1.7rem; }
  header p { margin: 0; }
  main { padding: 24px 16px; }
  form { background: #fff; padding: 24px; border-radius: 8px; border: 1px solid #ccd8d2;
         display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 18px; }
  label { display: block; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 10px; font: inherit; border: 1px solid #9db0a6; border-radius: 4px; }
  input:focus, select:focus, button:focus { outline: 3px solid #e0a526; outline-offset: 1px; }
  button { grid-column: 1 / -1; padding: 13px; font: inherit; font-weight: 700; cursor: pointer;
           background: #1f4d3a; color: #fff; border: 0; border-radius: 4px; }
  .box { padding: 16px 20px; margin-bottom: 18px; border-radius: 6px; background: #fff; border-left: 6px solid #1f4d3a; }
  .box strong { font-size: 1.4rem; }
  .error { border-color: #b3261e; }
</style>
</head>
<body>
<header><div>
  <h1>Student prediction</h1>
  <p>Enter the student's details and get the model's result.</p>
</div></header>
<main>
  {% if result %}
  <div class="box" role="status"><strong>{{ result.label }}</strong><br>
    Model probability: {{ result.confidence }}%</div>
  {% endif %}
  {% if error %}<div class="box error" role="alert">{{ error }}</div>{% endif %}

  <form method="post" action="/">
    {% for name in features %}
    <div>
      {% if name in selects %}
        <label for="f{{ loop.index }}">{{ "Parental support" if name == "ParentalSupport" else name }}</label>
        <select id="f{{ loop.index }}" name="{{ name }}">
          {% for value, text in selects[name] %}
          <option value="{{ value }}" {% if values.get(name) == value|string %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      {% else %}
        {% set label, low, high, step, default = numbers[name] %}
        <label for="f{{ loop.index }}">{{ label }}</label>
        <input id="f{{ loop.index }}" type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}"
               step="{{ step }}" value="{{ values.get(name, default) }}" required>
      {% endif %}
    </div>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result, error = None, None
    if request.method == "POST":
        try:
            row = {name: float(request.form[name]) for name in FEATURES}
            data = pd.DataFrame([row], columns=FEATURES)
            prediction = int(model.predict(data)[0])
            probability = model.predict_proba(data)[0].max()
            result = {"label": CLASS_LABELS[prediction],
                      "confidence": round(probability * 100, 1)}
        except (KeyError, ValueError):
            error = "Fill in every field with a valid number, then select Predict again."

    return render_template_string(PAGE, result=result, error=error, values=request.form,
                                  features=FEATURES, selects=SELECTS, numbers=NUMBERS)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))