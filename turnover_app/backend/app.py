# Flask server: API routes (health, glossary, predict, explain) and the website files.
# Run from the backend folder, for example: waitress-serve app:app
import logging
import os
import threading
import traceback

from flask import Flask, abort, jsonify, request, send_from_directory
from flask_cors import CORS

# Importing pipeline sets NUMBA_NUM_THREADS
import pipeline
from pipeline import llm
from pipeline.glossary import FIELD_INFO
from pipeline.config import (
    CATBOOST_PATH,
    CHOSEN_T,
    FRONTEND_DIR,
    MAX_EMPLOYEES,
    MAX_TEXT_CHARS,
    MODELS_DIR,
)
from pipeline.predictor import Predictor

# Log format shown in the terminal
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("turnover.app")


# Loads the models once (lazy, thread safe). A failed load is kept as a message so the API can report it.
class PredictorHolder:
    def __init__(self, predictor=None):
        self.predictor = predictor
        self.error = None
        self._lock = threading.Lock()

    # Return the predictor, loading it on the first call
    def get(self):
        if self.predictor is not None:
            return self.predictor
        with self._lock:
            if self.predictor is None:
                try:
                    log.info("Loading models from %s", MODELS_DIR)
                    self.predictor = Predictor()
                    self.error = None
                    log.info("Models loaded")
                except Exception as err:  # keep the server alive and report the reason
                    self.error = f"{type(err).__name__}: {err}"
                    log.error("Model loading failed\n%s", traceback.format_exc())
        return self.predictor


# Turn any value into clean text, cut to the maximum length
def read_text(value):
    return "" if value is None else str(value).strip()[:MAX_TEXT_CHARS]


# Check the request body and return a clean list of employees
def parse_employees(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("employees"), list):
        raise ValueError('The request must contain a list called "employees".')

    items = payload["employees"]
    if not items:
        raise ValueError("The list of employees is empty.")
    if len(items) > MAX_EMPLOYEES:
        raise ValueError(f"Too many employees. The limit is {MAX_EMPLOYEES} per request.")

    employees = []
    for i, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Row {i} is not valid.")
        emp = {
            "id": read_text(item.get("id")) or f"Employee {i}",
            "title": read_text(item.get("title")),
            "place": read_text(item.get("place")),
            "likes": read_text(item.get("likes")),
            "dislikes": read_text(item.get("dislikes")),
        }
        if not emp["likes"] and not emp["dislikes"]:
            raise ValueError(f"Row {i} ({emp['id']}) has no Likes and no Dislikes text.")
        employees.append(emp)
    return employees


# Build the Flask app. preload=True loads the models when the server starts.
def create_app(predictor=None, preload=False):
    app = Flask(__name__, static_folder=None)
    CORS(app)
    holder = PredictorHolder(predictor)

    if preload:
        holder.get()

    # Server and model status (used to check that everything is set up)
    @app.get("/api/health")
    def health():
        ready = holder.predictor is not None
        return jsonify({
            "status": "ready" if ready else ("error" if holder.error else "not loaded yet"),
            "error": holder.error,
            "threshold": CHOSEN_T,
            "model_file": str(CATBOOST_PATH),
            "preprocess_state_loaded": bool(ready and holder.predictor.state.loaded),
            "srpi_cutoffs_loaded": bool(ready and holder.predictor.priority.loaded),
            "gemini_configured": llm.is_configured(),
            "gemini_model": llm.GEMINI_MODEL,
        })

    @app.get("/api/config")
    def site_config():
        # "uat" shows the acknowledgement window and the UAT form buttons. "production" hides them
        mode = os.environ.get("APP_MODE", "uat").strip().lower()
        return jsonify({"mode": "production" if mode == "production" else "uat"})

    @app.get("/api/glossary")
    def glossary():
        # Description of every field in the SHAP chart (shown under the chart)
        return jsonify(FIELD_INFO)

    # Main route: predict turnover intention, priority and group topics for a list of employees
    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True)
        try:
            employees = parse_employees(payload)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

        predictor = holder.get()
        if predictor is None:
            return jsonify({"error": f"The model could not be loaded. {holder.error}"}), 503

        try:
            results, group_topics = predictor.predict_group(employees)
        except Exception as err:
            log.error("Prediction failed\n%s", traceback.format_exc())
            return jsonify({"error": f"Prediction failed. {type(err).__name__}: {err}"}), 500

        return jsonify({
            "results": results,
            "group_topics": group_topics,
            "meta": {"count": len(results), "threshold": CHOSEN_T, "model": "CatBoost"},
        })

    # Ask Gemini to write the summary of one result
    @app.post("/api/explain")
    def explain():
        # Gemini writes the explanation from the model results. The API key stays on the server.
        payload = request.get_json(silent=True)
        try:
            insight = llm.clean_insight(payload)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

        if not llm.is_configured():
            return jsonify({"error": "The Gemini API key is not set on the server."}), 503

        try:
            lines = llm.explain(insight)
        except llm.GeminiError as err:
            return jsonify({"error": str(err)}), 502

        return jsonify({"summary": lines, "source": "gemini", "model": llm.GEMINI_MODEL})

    # The website is served by the same server, so the browser needs no extra setting
    if FRONTEND_DIR.exists():
        @app.get("/")
        def index():
            return send_from_directory(FRONTEND_DIR, "index.html")

        @app.get("/<path:name>")
        def site_files(name):
            if name.startswith("api/"):
                abort(404)
            return send_from_directory(FRONTEND_DIR, name)

    return app


# The object that waitress / flask run
app = create_app(preload=os.environ.get("PRELOAD_MODELS", "1") == "1")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False, threaded=True)
