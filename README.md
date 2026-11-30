# TurnoverInsight backend (Flask)

## Folder layout
```
turnover_app/
  Dockerfile
  .dockerignore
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

## Run with Docker

Docker puts the website, the models and all packages into one image, so it runs the same way on any computer or server.

### Before build
1. Install Docker Desktop and open it. Wait until it shows "Engine running". Check with `docker version`.
2. Put `Dockerfile` and `.dockerignore` in the `turnover_app` folder, next to `backend` and `frontend`.
3. Check that `backend/models/` has all of these files:
   - `final_CatBoost.joblib`
   - `srpi_cutoffs.json`
   - `preprocess_state.json`
   - `bertopic/Dislikes_umap5.pkl`
   - `bertopic/Dislikes/n_7`
4. Check that `backend/.env` has `GEMINI_API_KEY=your_key` and `GEMINI_MODEL=...`. Do not put quotes around the values. The `.env` file is not copied into the image, so the key stays private.
5. The package versions are fixed in `backend/requirements.txt`. `pynndescent==0.5.13` is needed to load the saved UMAP file.

### Build the image
Open a terminal in the `turnover_app` folder and run:
```
docker build -t turnover-insight .
```
The first build downloads torch, the models and all packages. It takes a while and the image is large (several GB).

### Start the container
```
docker run --rm -p 7860:7860 --env-file backend/.env -e PRELOAD_MODELS=1 turnover-insight
```
- `-p 7860:7860` connects port 7860 of your computer to the container.
- `--env-file backend/.env` gives the Gemini key to the container.
- `PRELOAD_MODELS=1` loads the models when the container starts, so the first user does not wait.

Open `http://localhost:7860` in the browser. The log shows `0.0.0.0:7860`. This means the server listens on all addresses inside the container. It is not the address to open.

Check `http://localhost:7860/api/health` to see that the models and Gemini are ready. Press `Ctrl + C` in the terminal to stop the container.

### Put the image on another computer or server
1. Log in with `docker login`. Your Docker ID is the user name on hub.docker.com.
2. Create a **Private** repository on hub.docker.com. A public repository can be downloaded by anyone, and the image contains your models.
3. Push the image:
   ```
   docker tag turnover-insight YOUR_DOCKER_ID/turnover-insight:1
   docker push YOUR_DOCKER_ID/turnover-insight:1
   ```
4. On the server, run `docker login`, then:
   ```
   docker run -d -p 80:7860 --restart unless-stopped -e GEMINI_API_KEY=GEMINI_KEY -e PRELOAD_MODELS=1 DOCKER_ID/turnover-insight:1
   ```
   The website opens at the address of the server.

## API
- `GET /api/health` shows whether the models loaded.
- `POST /api/predict` with `{"employees":[{"id","title","place","likes","dislikes"}]}`.
