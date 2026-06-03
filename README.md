# 🍽️ RestaurantDemandAI — Food Demand Forecasting System

> Predict future restaurant food demand using **Prophet** time-series forecasting + **FastAPI** backend + **Next.js** frontend.

---

## 📁 Project Structure

```
restaurant-demand-forecast/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py               ← FastAPI app + CORS
│   │   ├── data/
│   │   │   └── restaurant_orders_sample.csv   ← Sample dataset
│   │   ├── model/                ← Trained Prophet model saved here
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── upload.py         ← POST /api/upload (CSV + training)
│   │       ├── forecast.py       ← GET  /api/forecast
│   │       ├── metrics.py        ← GET  /api/metrics, /api/eda
│   │       └── simulate.py       ← POST /api/simulate (no CSV needed)
│   ├── requirements.txt
│ ├── frontend/
│   ├── app/
│   │   ├── layout.tsx
│   │   ├── page.tsx              ← Main React UI (4 tabs)
│   │   └── globals.css
│   ├── package.json
│   ├── next.config.js
│   ├── tsconfig.json
│   ├── tailwind.config.ts
│   ├── postcss.config.js
│└── README.md
```

---

## 🔧 API Endpoints

| Method | Endpoint                    | Description                              |
|--------|-----------------------------|------------------------------------------|
| GET    | `/`                         | Health check                             |
| POST   | `/api/upload`               | Upload CSV & train Prophet model         |
| POST   | `/api/simulate`             | Generate synthetic data & train model    |
| GET    | `/api/forecast?days=30`     | Get N-day demand forecast                |
| GET    | `/api/forecast/weekly-summary` | Aggregated weekly demand             |
| GET    | `/api/forecast/monthly-summary`| Aggregated monthly demand            |
| GET    | `/api/metrics`              | Model performance metrics (MAE/RMSE/R²)  |
| GET    | `/api/eda`                  | EDA data (daily, by-DOW, by-month)       |
| GET    | `/api/training-status`      | Check if model is trained                |
| GET    | `/api/health`               | Backend health                           |

---


## 💻  Run Locally 

### Prerequisites
- Python 3.10 or 3.12
- Node.js 18+
- pip

---

### Step 1 — Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the backend server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend runs at → **http://localhost:8000**
Interactive API docs → **http://localhost:8000/docs**

---

### Step 2 — Frontend Setup

Open a **new terminal**:

```bash
cd frontend

# Install Node dependencies
npm install

# Start the dev server
npm run dev
```

Frontend runs at → **http://localhost:3000**

---

### Step 3 — Use the Application

1. Open **http://localhost:3000** in your browser
2. Click **"Use Simulated Data"** for an instant demo (no CSV needed), OR
3. Click **"Upload CSV"** and upload `backend/app/data/restaurant_orders_sample.csv`
4. Wait ~15–30 seconds for Prophet to train
5. Explore the 4 tabs: Overview · Forecast · Analysis · Insights

---

## 📊 CSV Format (for your own data)

Your CSV must contain at minimum:

```csv
date,orders
2023-01-01,95
2023-01-02,102
2023-01-03,88
...
```

**Supported column name aliases:**

| Field | Accepted names |
|-------|---------------|
| Date  | `date`, `order_date`, `Order Date`, `ds` |
| Orders| `orders`, `demand`, `sales`, `num_orders`, `y` |

---

## 🧠 Models Used

| Model   | Role                  | Why chosen                              |
|---------|-----------------------|-----------------------------------------|
| Prophet | Primary forecaster    | Handles seasonality, holidays, trends out of the box |
| Scikit-learn | Metrics evaluation | MAE, RMSE, R² calculation            |

**Prophet configuration:**
- Yearly + weekly seasonality (multiplicative mode)
- Custom monthly & quarterly seasonality
- 95% confidence intervals
- Changepoint prior = 0.08 (moderate flexibility)

---

## 🌐 Environment Variables

| Variable               | Default                 | Description              |
|------------------------|-------------------------|--------------------------|
| `NEXT_PUBLIC_API_URL`  | `http://localhost:8000` | Backend API URL          |

For production, set this in `frontend/.env.local`:
```
NEXT_PUBLIC_API_URL=https://your-backend-domain.com
```

---

## ✅ Troubleshooting

| Problem | Solution |
|---------|----------|
| `Prophet install fails` | Run inside Docker, or install `cmdstan` manually |
| `CORS error in browser` | Ensure backend is on port 8000, not another port |
| `Model not found (400)` | Click "Use Simulated Data" first to train the model |
| `Port already in use` | Kill existing processes on 3000/8000, or change ports in docker-compose |

---

## 📦 Deliverables

- ✅ `backend/` — FastAPI REST API with Prophet ML model
- ✅ `frontend/` — Next.js dashboard with 4 analysis tabs
- ✅ `backend/app/data/restaurant_orders_sample.csv` — 912-day sample dataset
- ✅ API docs auto-generated at `/docs` (Swagger UI)
