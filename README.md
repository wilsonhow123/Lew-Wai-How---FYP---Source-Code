# TurnoverInsight backend (Flask)

## Folder layout
```
turnover_app/
  backend/   app.py, pipeline/, requirements.txt, export_preprocess_state.py, models/
  frontend/  index.html, predict.html, style.css, script.js
```

## Set up (once)
1. Open the main.ipynb and complete the environment configuration.
2. Open terminal and input `.venv\Scripts\activate` to run with the virtual environment
3. Use `python -m ensurepip --upgrade` to install or restore pip inside the virtual environment
4. Use `python -m pip install -r turnover_app/backend/requirements.txt` to install the required packages.
5. Copy these files from the notebook folder into `backend/models/`:
   - `final_CatBoost.joblib`
   - `bertopic/Dislikes/n_7`
   - `srpi_cutoffs.json`
6. Fill in the GEMINI_API_KEY and GEMINI_MODEL in the environment file.
7. In the notebook project folder run: `python turnover_app/backend/export_preprocess_state.py --data-dir data`
   This creates `models/preprocess_state.json` (Title and Place typo counts and the top 100 lists).
8. The first start downloads the RoBERTa sentiment model and MiniLM from Hugging Face (internet needed once).

## Run
cd into the backend folder
Then, use 
`
cd "turnover_app\backend"
python -m waitress --listen=127.0.0.1:5000 app:app
`.

## API
- `GET /api/health` shows whether the models loaded.
- `POST /api/predict` with `{"employees":[{"id","title","place","likes","dislikes"}]}`.
