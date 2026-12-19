<div align="center">

<br />

# 🚘 AutoWorth
### 3D Interactive Used Car Showroom & Real-Time Market Valuation Engine

<p align="center">
  <em>From raw market listings to an interactive 360° WebGL showroom and sub-second ML price API.</em>
</p>

<p align="center">
  <a href="https://auto-worth-lab07.vercel.app">
    <img src="https://img.shields.io/badge/🚀_LIVE_APP-auto--worth--lab07.vercel.app-0C8A7B?style=for-the-badge" alt="Live App" />
  </a>
  <a href="https://auto-worth-lab07.vercel.app/docs">
    <img src="https://img.shields.io/badge/⚡_SWAGGER_API-/docs-0F1E36?style=for-the-badge" alt="Swagger Docs" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-0F1E36?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-REST_Service-0C8A7B?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/3D_Engine-Google_model--viewer_(.glb)-7CC6FE?style=flat-square&logo=googlechrome&logoColor=0F1E36" alt="3D WebGL" />
  <img src="https://img.shields.io/badge/scikit--learn-R²_0.90_|_MAE_1.24L-0C8A7B?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Hosted_on-Vercel_Edge-0F1E36?style=flat-square&logo=vercel&logoColor=white" alt="Vercel" />
</p>

<p align="center">
  <a href="#-what-makes-autoworth-different">Features</a> •
  <a href="#-3d-vehicle-showroom--price-tiers">3D Showroom</a> •
  <a href="#-inside-the-ml-engine">ML Model</a> •
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-api-playground">API Reference</a> •
  <a href="#-local-quickstart">Quickstart</a>
</p>

<br />

![AutoWorth 3D Showroom](public/preview.png)


</div>

---

## ✨ What Makes AutoWorth Different

Most ML deployment demos stop at a plain HTML form. **AutoWorth** turns a regression model trained on **3,828 Pakistani automobile listings** into a responsive product experience:

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🧊 True 360° 3D Car Displays</h3>
      <p>
        Every supported vehicle renders on a borderless WebGL turntable powered by Google <code>&lt;model-viewer&gt;</code>. Drag 360° to inspect body lines, scroll to zoom, toggle continuous showroom rotation, or snap between <b>Front 3/4</b>, <b>Side</b>, and <b>Rear 3/4</b> camera angles.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3>📊 Instant Valuation + Confidence Bounds</h3>
      <p>
        Adjusting model, year, mileage, or fuel triggers debounced predictions against a calibrated <b>Multiple Linear Regression</b> model (<b>R² = 0.90</b>)—displaying the point estimate in <b>Lakh PKR</b> alongside its <b>±1.24 Lakh</b> expected spread.
      </p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🛡️ Contract-Driven FastAPI Backend</h3>
      <p>
        On page load, the UI hydrates its allowed options directly from <code>GET /options</code>. On submit, <b>Pydantic</b> enforces strict domain bounds server-side and flags edge-case cars (high mileage <code>≥ 200k km</code>, early years, or <code>CNG</code> kits) with buyer cautions.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3>☁️ Edge CDN + Serverless Split</h3>
      <p>
        Custom <code>vercel.json</code> routing excludes heavy 3D <code>.glb</code> meshes from the Python serverless bundle so models stream globally from <b>Vercel's Edge CDN</b> while inference executes in milliseconds.
      </p>
    </td>
  </tr>
</table>

**AI Car Valuation Chatbot:** The website includes an MCP-powered AI chatbot that uses Gemini and AutoWorth's MCP tools to estimate prices, compare vehicles, and analyze whether a seller's asking price is fair.

---

## 🚘 3D Vehicle Showroom & Price Tiers

Each car in the dataset is paired with its own **3D `.glb` asset** in `public/` that hot-swaps onto the turntable when selected. Below is how each vehicle tier shifts base valuation relative to the **Suzuki Alto** reference baseline:

| 3D Mesh (`public/`) | Vehicle | Make & Class | Interactive 3D Controls | Base Tier Offset vs. Alto | Relative Tier Scale |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `mehran.glb` | **Mehran VXR** | Suzuki · Hatchback | 360° Orbit · Zoom · Presets | **`−2.98 Lakh`** | `░░░` *(Entry Tier)* |
| `alto.glb` | **Alto** | Suzuki · Hatchback | 360° Orbit · Zoom · Presets | **`0.00 Lakh`** | `█████` *(Baseline)* |
| `cultus.glb` | **Cultus VXR** | Suzuki · Hatchback | 360° Orbit · Zoom · Presets | **`+0.26 Lakh`** | `█████▌` |
| `city.glb` | **City IVTEC** | Honda · Sedan | 360° Orbit · Zoom · Presets | **`+5.21 Lakh`** | `█████████` |
| `corolla.glb` | **Corolla GLI** | Toyota · Sedan | 360° Orbit · Zoom · Presets | **`+6.83 Lakh`** | `██████████▌` |
| `civic.glb` | **Civic** | Honda · Sedan | 360° Orbit · Zoom · Presets | **`+8.93 Lakh`** | `████████████` |

> [!TIP]
> **Live Benchmark Check:** Selecting **Honda Civic · 2016 · 60,000 km · Petrol** loads `civic.glb` onto the 360° turntable and predicts **`20.01 Lakh PKR`** (`Expected Range: 18.77 – 21.25 Lakh PKR`).

---

## 🧠 Inside the ML Engine

Trained on **3,828 cleaned Pakistani used car listings** (`2005–2018` model years, `1,000–300,000 km`, 80/20 split with `3,062` training and `766` unseen test records, `random_state=42`).

### Learned Pricing Equation

$$\hat{y} = 14.50 - 0.679(\text{Age}) - 0.0118(\text{KM}_k) - 0.10(\text{CNG}) + \sum \beta_i\,\text{Model}_i$$

- **Age Depreciation (`−0.68 Lakh / yr`):** Every additional year reduces fair cash value by ~68,000 PKR, holding model and mileage constant.
- **Odometer Wear (`−1.18 Lakh / 100k km`):** Every 100,000 km driven reduces value by ~1.18 Lakh PKR.
- **Fuel Adjustment (`−0.10 Lakh` for CNG):** Captures market valuation differences between factory Petrol and CNG configurations.

### Why Multi-Feature Regression Won (Same 766 Unseen Test Ads)

| Model Architecture | Input Features | Test MAE *(Lower is better)* | Test RMSE | Test $R^2$ *(Higher is better)* |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline (Simple OLS)** | `Age` only | `3.08 Lakh` | `3.88 Lakh` | `0.54` |
| **Production (AutoWorth)** | `Age` + `KM_k` + `CNG` + 5 One-Hot Car Tiers | **`1.24 Lakh`** | **`1.83 Lakh`** | **`0.90`** |

---


## 🏗️ System Architecture

![AutoWorth System Architecture](public/architecture.svg)

| Component | Technology | Role |
| :--- | :--- | :--- |
| **3D Asset Delivery** | Vercel Edge CDN (`public/`) | Streams the six `.glb` 3D car meshes directly to the browser without slowing down the API |
| **Frontend Showroom** | HTML5 · CSS3 · JS · Google `model-viewer` | Renders the 360° interactive car turntable and sends live form updates |
| **REST API** | FastAPI · Pydantic | Validates inputs, checks service health, and formats predictions + buyer cautions |
| **ML Inference** | `scikit-learn` · `joblib` | Runs the trained Multiple Linear Regression model (`R² = 0.90`, `MAE = 1.24 Lakh`) |
| **AI Chatbot** | Gemini · Model Context Protocol (MCP) | Powers the website chat assistant and connects it to AutoWorth valuation tools for estimates, comparisons, and price analysis |
```

| Component | Technology | Role |
| :--- | :--- | :--- |
| **3D Asset Delivery** | Vercel Edge CDN (`public/`) | Streams the six `.glb` 3D car meshes directly to the browser without slowing down the API |
| **Frontend Showroom** | HTML5 · CSS3 · JS · Google `model-viewer` | Renders the 360° interactive car turntable and sends live form updates |
| **REST API** | FastAPI · Pydantic | Validates inputs, checks service health, and formats predictions + buyer cautions |
| **ML Inference** | `scikit-learn` · `joblib` | Runs the trained Multiple Linear Regression model (`R² = 0.90`, `MAE = 1.24 Lakh`) |
```

| Layer | Technology | Responsibility |
| :--- | :--- | :--- |
| **Interactive Frontend** | HTML5 · CSS3 · Vanilla JS · `<model-viewer>` | Renders the 360° 3D car turntable, syncs sliders/inputs, and displays live valuations |
| **Inference API** | FastAPI · Pydantic · `joblib` · `scikit-learn` | Validates vehicle specs, executes `car_price_model.joblib`, and computes confidence bounds |
| **Asset Delivery** | Vercel Edge CDN (`public/`) | Streams the six `.glb` 3D vehicle models globally without inflating serverless function size |
| **AI Chatbot** | Gemini · Model Context Protocol (MCP) | Handles conversational estimates, comparisons, and price analysis through MCP valuation tools |

---

## 🔌 API Playground

All endpoints are live and interactive at **[auto-worth-lab07.vercel.app/docs](https://auto-worth-lab07.vercel.app/docs)**.

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness check verifying the API service and `car_price_model.joblib` loaded cleanly |
| `GET` | `/options` | Returns allowed `models`, `fuels`, `year_range`, `kms_range`, and evaluation metrics |
| `POST` | `/predict` | Validates vehicle parameters and returns estimated price, spread range, and caution flags |

<details>
<summary><b>📋 Copy-Paste <code>curl</code> & JSON Examples</b></summary>

#### 1. Check Service Health
```bash
curl [https://auto-worth-lab07.vercel.app/health](https://auto-worth-lab07.vercel.app/health)
```
```json
{
  "status": "ok",
  "model_loaded": true,
  "artifact": "car_price_model.joblib",
  "features_count": 8
}
```

#### 2. Predict Vehicle Price
```bash
curl -X POST [https://auto-worth-lab07.vercel.app/predict](https://auto-worth-lab07.vercel.app/predict) \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "Civic",
    "year": 2016,
    "kms_driven": 60000,
    "fuel": "Petrol"
  }'
```
```json
{
  "predicted_price_lakh": 20.01,
  "currency": "Lakh PKR",
  "spread_lakh": 1.24,
  "range_lakh": [18.77, 21.25],
  "warning": null
}
```

</details>

---

## 📁 Repository Structure

```text
auto-worth-lab07/
├── data/
│   ├── car_price_model.joblib  # Serialized model and column order
│   ├── input_schema.json       # Machine-readable prediction contract
│   └── metadata.json           # Model card and evaluation metrics
├── frontend/
│   └── index.html              # Responsive showroom and predictor UI
├── mcp_server/
│   ├── __init__.py
│   └── server.py               # MCP valuation tools
├── public/                     # 360° 3D .glb vehicle assets served via Vercel Edge CDN
│   ├── alto.glb
│   ├── city.glb
│   ├── civic.glb
│   ├── corolla.glb
│   ├── cultus.glb
│   └── mehran.glb
├── scripts/
│   └── assistant.py            # Optional terminal MCP/AI client
├── main.py                     # FastAPI application (/health, /options, /predict)
├── requirements.txt            # Python runtime dependencies
├── vercel.json                 # Serverless routing & CDN exclusion rules for public/*.glb
└── .gitignore                  # Excludes local virtual environments and bytecode cache
```

---

## 🚀 Local Quickstart

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/auto-worth-lab07.git
cd auto-worth-lab07

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies and launch Uvicorn
pip install -r requirements.txt
uvicorn main:app --reload
```

Open **`http://127.0.0.1:8000`** for the **3D Showroom & Predictor**, or **`http://127.0.0.1:8000/docs`** for **Swagger UI**.

---

<div align="center">

**CS-3105 Machine Learning Lab · Lab 07**  
*Model Training, Serialization, REST API Serving & Cloud Deployment*  
Instructed by **Engr. Muhammad Awais**

</div>
