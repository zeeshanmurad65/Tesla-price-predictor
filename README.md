# 📈 TSLA Next-Day Return & Price Predictor

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Nginx](https://img.shields.io/badge/Nginx-Reverse%20Proxy-009639)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![AWS EC2](https://img.shields.io/badge/AWS-EC2-FF9900)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-brightgreen)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![DVC](https://img.shields.io/badge/Data-DVC-945DD6)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Project Overview

**TSLA Next-Day Return & Price Predictor** is a containerized, end-to-end machine learning web application that forecasts Tesla's next-day stock return and closing price from daily market data (**Open**, **High**, **Low**, **Close**, **Volume**, and **Date**).

The application replaces a monolithic prototype with a decoupled production-style architecture: a **FastAPI** inference service backed by serialized **LightGBM** and **XGBoost** (11-feature) models, paired with a dark-mode HTML/JS frontend served by **Nginx** as a reverse proxy. Both services are orchestrated with **Docker Compose** and deployed on **AWS EC2**.

---

## 🏗️ Architecture

```text
User Browser
     │  HTTP (Port 8080)
     ▼
[tesla-frontend]  Nginx (nginx:alpine)
     │  Serves index.html
     │  Proxies /api/* ──► http://backend:8000/
     ▼
[tesla-backend]   FastAPI + Uvicorn (python:3.12-slim)
     │  Loads models + seed history
     ▼
[Models/]         Lgb_model.pkl | Xgb_model.pkl | seed_history.csv
```

Routing API calls through Nginx at `/api/predicter` removes hardcoded `127.0.0.1` URLs so the exact same containers work both locally and on cloud servers without code changes.

---

## 📸 Demo & Screenshots

![App Interface](user.png)

*(Optional: replace this line with your live link once an Elastic IP or domain is attached, e.g., `Live Demo: http://http://13.60.9.185:8080`.)*

---

## ✨ Key Features

- **Dual-Model Inference:** Switch between **LightGBM (11-Feature)** and **XGBoost (11-Feature)** models directly from the UI.
- **Live Health Check & Interactive UI:** Clean dark-mode interface displaying real-time API status and configurable endpoint URL (`/api/predicter`).
- **Historical Feature Seeding:** Uses `Models/seed_history.csv` alongside user-provided OHLCV and date inputs.
- **Nginx Reverse Proxy:** Serves the static frontend and forwards `/api/` requests internally to FastAPI over the Docker network.
- **Containerized Multi-Service Setup:** Builds and runs reproducibly with a single `docker compose up --build -d` command (`restart: unless-stopped`).
- **Pipeline Versioning:** Tracks data and pipeline stages using **DVC** (`dvc.yaml`, `dvc.lock`).
- **Interactive API Docs:** Auto-generated Swagger UI available locally at `/docs`.

---

## 🛠️ Tech Stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic
- **Frontend:** HTML, CSS, JavaScript, Nginx (`nginx:alpine`)
- **Machine Learning:** LightGBM, XGBoost, Scikit-Learn, Pandas, NumPy, Pickle
- **Data & Pipeline Versioning:** DVC
- **Containerization & Cloud:** Docker, Docker Compose, AWS EC2 (Ubuntu)

---

## 📂 Project Structure

```text
Tesla-price-predictor/
├── Backend/
│   ├── Dockerfile          # Python 3.12-slim + libgomp1 + Uvicorn
│   └── main.py             # FastAPI inference API
├── Frontend/
│   ├── Dockerfile          # Nginx Alpine image
│   ├── index.html          # Dark-mode web UI (/api/predicter)
│   └── nginx.conf          # Reverse proxy /api/ -> http://backend:8000/
├── Models/
│   ├── Lgb_model.pkl       # Serialized LightGBM model
│   ├── Xgb_model.pkl       # Serialized XGBoost model
│   └── seed_history.csv    # Seed history for feature engineering
├── data/                   # Dataset directory
├── reports/                # Evaluation reports / figures
├── src/                    # Training & pipeline scripts
├── clean.py                # Data cleaning script
├── docker-compose.yml      # Multi-container orchestration
├── dvc.yaml                # DVC pipeline definition
├── dvc.lock                # Locked DVC pipeline state
├── requirements.txt        # Python dependencies
├── .dockerignore
├── .dvcignore
├── .gitignore
└── README.md
```

---

## ⚙️ Run Locally with Docker Compose

### Prerequisites
- [Git](https://git-scm.com/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (with Docker Compose v2)

### 1. Clone the Repository
```bash
git clone [https://github.com/zeeshanmurad65/Tesla-price-predictor.git](https://github.com/zeeshanmurad65/Tesla-price-predictor.git)
cd Tesla-price-predictor
```

### 2. Build and Start the Containers
```bash
docker compose up --build -d
```

### 3. Verify & Open the App
```bash
docker compose ps
docker compose logs backend --tail 40
```

- **Web App:** `http://localhost:8080`
- **FastAPI Docs (Swagger UI):** `http://localhost:8000/docs`
- **Prediction Endpoint (via Nginx):** `POST http://localhost:8080/api/predicter`

### 4. Stop the Containers
```bash
docker compose down
```

---

## ☁️ AWS EC2 Deployment

1. **Launch an Ubuntu EC2 instance** (with sufficient RAM for LightGBM/XGBoost builds, e.g., `t3.small` or larger).
2. **Configure Security Group inbound rules:**
   - **SSH (`22`)** → **My IP** (restrict administrative access)
   - **Custom TCP (`8080`)** → `0.0.0.0/0` (public web app access)
   - Keep **Port `8000`** closed to the public—Nginx proxies `/api/` traffic internally.
3. **Install Docker & Docker Compose on the EC2 instance:**
   ```bash
   sudo apt update
   sudo apt install -y docker.io docker-compose-v2 tmux
   sudo usermod -aG docker ubuntu
   newgrp docker
   ```
4. **Clone the repository** (recommended over uploading local virtual environments) and launch inside `tmux`:
   ```bash
   git clone [https://github.com/zeeshanmurad65/Tesla-price-predictor.git](https://github.com/zeeshanmurad65/Tesla-price-predictor.git)
   cd Tesla-price-predictor
   tmux new -s tesla
   docker compose up --build -d
   ```
   *(Detach without stopping the server: `Ctrl + B`, then `D`.)*
5. **Access your live app:** Open `http://<EC2-PUBLIC-IP>:8080` in any browser.

### Engineering Notes
- **LightGBM system dependency:** `Backend/Dockerfile` installs `libgomp1` on `python:3.12-slim` to prevent `OSError: libgomp.so.1` crashes at startup.
- **No hardcoded hosts:** `Frontend/index.html` calls `/api/predicter`, proxied by `Frontend/nginx.conf` to `http://backend:8000/`.

---

## 🗺️ Roadmap

- Attach an **Elastic IP** and custom domain with **HTTPS (TLS)** to remove browser HTTP warnings.
- Log experiments and register models with **MLflow** backed by **AWS S3**.
- Add **GitHub Actions CI/CD** for automated builds and EC2 redeployments on push.
- Pin exact `scikit-learn` / model dependency versions in `requirements.txt` to eliminate unpickling version warnings.

---

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only** and does not constitute financial or investment advice.

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.