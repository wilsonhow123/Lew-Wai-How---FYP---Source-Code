# TurnoverInsight backend (Flask)

## Folder layout
```
turnover_app/
  Dockerfile
  .dockerignore
  backend/   app.py, pipeline/, requirements.txt, export_preprocess_state.py, models/
  frontend/  index.html, predict.html, style.css, script.js, mode.js, consent.js, UAT_Form.pdf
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
6. Fill in the GEMINI_API_KEY, GEMINI_MODEL and APP_MODE in the environment file (`backend/.env`). See **UAT version and production version**.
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

## UAT version and production version

The website has two versions. Both use the same code and the same Docker image. The line `APP_MODE` in the environment file (`backend/.env`) decides which version the server shows.

```
APP_MODE=uat
```
or
```
APP_MODE=production
```
Do not put quotes around the value.

| | `APP_MODE=uat` | `APP_MODE=production` |
|---|---|---|
| Acknowledgement window before the first use | Shown | Hidden |
| "Download UAT form" button in the navigation bar | Shown | Hidden |
| UAT labels and notes on the landing page and in the footer | Shown | Hidden |
| Prediction, explanation and charts | Same | Same |

- If `APP_MODE` is missing or has any other value, the server shows the UAT version.
- Restart the server after you change the value. A Docker container needs to be started again.
- The browser reads the version from `GET /api/config`. The result is `{"mode": "uat"}` or `{"mode": "production"}`.
- The acknowledgement window is shown once in each browser. The browser remembers the answer.
- `UAT_Form.pdf` in the `frontend` folder is the file that testers download.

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
4. Check that `backend/.env` has `GEMINI_API_KEY=your_key`, `GEMINI_MODEL=...` and `APP_MODE=uat` (or `production`). Do not put quotes around the values. The `.env` file is not copied into the image, so the key stays private.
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
- `--env-file backend/.env` gives the Gemini key and the website version (`APP_MODE`) to the container.
- `PRELOAD_MODELS=1` loads the models when the container starts, so the first user does not wait.

Open `http://localhost:7860` in the browser. The log shows `0.0.0.0:7860`. This means the server listens on all addresses inside the container. It is not the address to open.

Check `http://localhost:7860/api/health` to see that the models and Gemini are ready. Check `http://localhost:7860/api/config` to see which version is running. Press `Ctrl + C` in the terminal to stop the container.

### Put the image on another computer or server
1. Log in with `docker login`. Docker ID is the user name on hub.docker.com.
2. Create a **Private** repository on hub.docker.com. A public repository can be downloaded by anyone, and the image contains your models.
3. Push the image:
   ```
   docker tag turnover-insight DOCKER_ID/turnover-insight:latest
   docker push DOCKER_ID/turnover-insight:latest
   ```
4. On the server, run `docker login`. The steps to pull and start the image are in **Deploy on AWS EC2**.

## Deploy on AWS EC2

This section runs the pushed image on a cloud server. The steps use an Ubuntu server on Amazon EC2. Other cloud providers work in the same way, because only Docker is needed on the server.

### 1. Create the server
1. Open the EC2 console and choose the region closest to the users.
2. Choose **Launch instance** and use these settings:
   - Image: Ubuntu Server LTS
   - Instance type: `c7i-flex.large` (2 vCPU and 4 GB memory). The models need about 2 to 3 GB of memory, so a 1 GB or 2 GB instance is too small.
   - Storage: 20 GB gp3. The image needs about 5 GB after it is unpacked, and a pull needs extra space for a short time.
   - Key pair: create one and keep the `.pem` file safe.
3. In the network settings, create a security group with only three inbound rules:

| Port | Type | Source |
|---|---|---|
| 22 | SSH | Your own IP address only |
| 80 | HTTP | 0.0.0.0/0 |
| 443 | HTTPS | 0.0.0.0/0 |

Do not open port 7860. Nginx receives the traffic on port 80 and port 443. It passes each request to the container.

4. Choose **Launch instance** and wait until the state is **Running**.

### 2. Connect to the server
Use the **Connect** button in the EC2 console, or run this command on your computer:
```
ssh -i your-key.pem ubuntu@SERVER_PUBLIC_IP
```
The public IP address is in the instance details.

### 3. Install Docker
Run these commands on the server:
```
sudo apt update
sudo apt install -y docker.io
sudo systemctl enable --now docker
sudo usermod -aG docker ubuntu
```
Log out and connect again. Then run `docker ps`. An empty table means Docker works.

### 4. Add swap
Swap is disk space that the system uses when memory is full. It stops the container from being killed during the short memory peak at start-up and during large batch uploads.
```
sudo dd if=/dev/zero of=/swapfile bs=1M count=3072
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```
Run each command once. Check with `free -h`. The Swap row must show 3.0Gi.

### 5. Pull the image
```
docker login
docker pull DOCKER_ID/turnover-insight:latest
```
Use a personal access token with read-only permission as the password. Create it in the Docker Hub account settings.

### 6. Store the Gemini key and the website version
Create an env file on the server so the key does not stay in the command history:
```
nano ~/app.env
```
Write these three lines. Do not use quotes:
```
GEMINI_API_KEY=your_key
GEMINI_MODEL=MODEL_NAME
APP_MODE=production
```
`APP_MODE=production` starts the production version. Use `APP_MODE=uat` for the UAT version.
Save with `Ctrl + O` and `Enter`, then exit with `Ctrl + X`. Restrict the file:
```
chmod 600 ~/app.env
```

### 7. Start the container
```
docker run -d --name turnover \
  --restart unless-stopped \
  -p 127.0.0.1:7860:7860 \
  --env-file ~/app.env \
  -e PRELOAD_MODELS=1 \
  --log-opt max-size=10m --log-opt max-file=3 \
  DOCKER_ID/turnover-insight:latest
```
- `--env-file ~/app.env` gives the Gemini key and the website version to the container.
- `-d` runs the container in the background. It keeps running after the terminal is closed.
- `--restart unless-stopped` starts the container again after a crash or a server restart.
- `-p 127.0.0.1:7860:7860` opens port 7860 of the container to the server itself only. Users reach the container through Nginx in step 10. Docker port rules skip the Ubuntu firewall, so the `127.0.0.1` part is needed to keep port 7860 closed to the internet.
- `--log-opt` limits the log size so the disk does not fill up.

### 8. Check the container
On the server:
```
docker logs -f turnover
curl -s localhost:7860/api/health
curl -s localhost:7860/api/config
```
The log shows that the server is listening when the models are loaded. The health check shows whether the models and Gemini are ready. Press `Ctrl + C` to leave the log.

### 9. Point the domain to the server
The website uses the free domain from DigitalPlat FreeDomain. Cloudflare manages its DNS records.

1. Give the server a fixed IP address. In the EC2 console open **Network & Security > Elastic IPs**. Choose **Allocate Elastic IP address**. Then choose **Actions > Associate Elastic IP address** and select the instance. The address stays the same after the server stops and starts. An Elastic IP that is not attached to a running instance is still charged.
2. In Cloudflare choose **Add a domain**, enter the domain name and select the free plan. Cloudflare shows two nameservers.
3. Register the domain on the DigitalPlat dashboard. Choose **External nameservers** and enter the two nameservers from Cloudflare.
4. In Cloudflare open **DNS > Records** and add one record:

| Type | Name | Content | Proxy status |
|---|---|---|---|
| A | @ | Elastic IP address | DNS only (grey cloud) |

5. Wait until Cloudflare shows the domain as **Active**. Then check on your computer:
   ```
   nslookup the_domain_name
   ```
   The result must show the Elastic IP address.

### 10. Set up Nginx
Nginx is a web server. It receives the requests from the internet and passes them to the container on port 7860.

Install Nginx and Certbot:
```
sudo apt install -y nginx certbot python3-certbot-nginx
```
Create the site file:
```
sudo nano /etc/nginx/sites-available/turnover
```
Write this configuration:
```nginx
server {
    listen 80;
    server_name the_domain_name;

    client_max_body_size 20M;

    location / {
        proxy_pass http://127.0.0.1:7860;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 300s;
    }
}
```
- `client_max_body_size 20M` raises the upload limit. Nginx accepts only 1 MB by default, so a large batch upload fails with error 413.
- `proxy_read_timeout 300s` gives the models up to 5 minutes to answer. Nginx stops waiting after 60 seconds by default, so a long prediction fails with error 504.

Turn on the site and remove the default page:
```
sudo ln -s /etc/nginx/sites-available/turnover /etc/nginx/sites-enabled/
sudo rm /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx
```
`nginx -t` checks the file for errors. The reload runs only when the check passes.

Check that Nginx reaches the container:
```
curl -sL https://the_domain_name/api/health
```
The result is the same as in step 8.

### 11. Add HTTPS
Run this step only after `nslookup` in step 9 shows the Elastic IP address. Certbot gets a free certificate from Let's Encrypt:
```
sudo certbot --nginx -d the_domain_name
```
Enter an email address and accept the terms. Choose the option to redirect HTTP to HTTPS. Certbot updates the Nginx file by itself.

The certificate lasts 90 days. Certbot renews it automatically. Test the renewal with:
```
sudo certbot renew --dry-run
```

Open the domain name in the browser.

### Check the disk and memory
```
df -h /
docker system df
docker stats turnover
```

### Update to a new image
Remove the old image before the pull, so the disk has space for the new one:
```
docker stop turnover
docker rm turnover
docker image prune -a -f
docker pull DOCKER_ID/turnover-insight:latest
```
Then run the command in step 7 again. The version stays the same, because `APP_MODE` is in the env file. Nginx and the certificate need no change.

## API
- `GET /api/health` shows whether the models loaded.
- `GET /api/config` shows the website version (`uat` or `production`).
- `POST /api/predict` with `{"employees":[{"id","title","place","likes","dislikes"}]}`.
