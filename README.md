# RAMDA — AI Decision Support Platform

A premium, production-quality web application that evaluates restaurant business
opportunities using **Artificial Intelligence, Explainable AI (SHAP), Monte
Carlo Simulation, and the RAMDA algorithm** — before you invest.

This project is a **frontend modernization** of an existing Streamlit
application. The entire AI backend (all eight agents, models, SHAP
calculations, and mathematical formulas) is **preserved exactly** — the React
frontend is only a presentation layer that talks to a thin FastAPI wrapper.

---

## Architecture

```
Engineering Major Project/
├── frontend/                 # NEW — React + Vite + TypeScript + Tailwind
│   ├── src/
│   │   ├── pages/            # Landing, Assessment, Summary, Journey, Analytics, Reports, About
│   │   ├── components/         # UI primitives, layout, analysis runner
│   │   ├── context/            # Analysis state (React context)
│   │   ├── lib/                # API client + utilities
│   │   └── types/              # TypeScript types mirroring backend schemas
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── tailwind.config.js
│   └── postcss.config.cjs
├── backend/                    # NEW — FastAPI wrapper (no AI logic)
│   ├── main.py                 # FastAPI app + endpoints
│   ├── pipeline.py             # Adapter that calls the existing agents
│   ├── schemas.py              # Pydantic request/response models
│   ├── requirements.txt
│   └── API.md                  # API documentation
├── src/                        # EXISTING — AI agents (untouched)
│   ├── prediction_agent.py
│   ├── explainability_agent.py
│   ├── simulation_agent.py
│   ├── financial_agent.py
│   ├── risk_agent.py
│   ├── decision_agent.py
│   ├── ramda_agent.py
│   └── strategy_agent.py
├── app.py                      # EXISTING — Streamlit dashboard (untouched)
├── datasets/                   # EXISTING — datasets (untouched)
├── models/                     # EXISTING — trained models (untouched)
├── tests/                      # EXISTING — tests (untouched)
└── README.md
```

### How the frontend talks to the backend

1. The React app calls `POST /api/analyze` (proxied to FastAPI during dev).
2. FastAPI's `pipeline.run_assessment()` calls the **exact same Python agents**
   that `app.py` (Streamlit) uses, in the **exact same order**, with the
   **exact same parameters and seeds**.
3. The pipeline returns a JSON-serializable dict that FastAPI serializes and
   returns to the frontend.
4. **No calculation, formula, threshold, or model artifact is duplicated in
   JavaScript.** The frontend only renders the JSON.

---

## Prerequisites

- **Python 3.10+** (with the existing project dependencies installed)
- **Node.js 18+** and **npm**

---

## Setup

### 1. Backend (FastAPI)

```bash
# From the project root
cd backend
pip install -r requirements.txt
```

Start the API server:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The API will be available at `http://127.0.0.1:8000`.
Interactive docs: `http://127.0.0.1:8000/docs`

### 2. Frontend (React)

```bash
# From the project root
cd frontend
npm install
npm run dev
```

The app will be available at `http://localhost:5173`.

> The Vite dev server proxies `/api/*` to `http://127.0.0.1:8000`
> (see `frontend/vite.config.ts`).

### 3. Production build

```bash
# Frontend
cd frontend
npm run build        # outputs to frontend/dist/

# Backend (serve the built frontend)
cd backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

---

## Usage

1. Open `http://localhost:5173` in your browser.
2. Click **"Start Business Assessment"** in the hero section.
3. Complete the 6-step wizard (Location → Size → Footfall → Pricing →
   Competition → Investment).
4. Click **"Run AI Analysis"** — watch the animated agent pipeline run.
5. Review the **Executive Summary**, explore the **Decision Journey**
   timeline, dive into **Analytics**, and **download a PDF report**.

---

## API Endpoints

| Method | Endpoint              | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | `/`                   | Health check                         |
| GET    | `/api/health`         | Health check                         |
| GET    | `/api/options/cities` | City options                         |
| GET    | `/api/options/cuisines` | Cuisine options                    |
| POST   | `/api/analyze`        | Run the full multi-agent assessment  |

See [`backend/API.md`](backend/API.md) for full request/response schemas.

---

## Testing

All existing tests pass unchanged:

```bash
python tests/test_prediction_refactor.py
python tests/test_explainability.py
python full_system_test.py
python sanity_test_simulation.py
python src/sanity_test.py --num-scenarios 20
```

---

## AI Agents

The platform orchestrates eight specialized AI agents, each responsible for a
distinct phase of the decision pipeline:

| Agent | Purpose |
|-------|---------|
| **Prediction Agent** | Forecasts monthly revenue and success probability using trained Random Forest models. |
| **Explainability Agent** | Uses SHAP (TreeExplainer) to reveal which features drive each prediction. |
| **Simulation Agent** | Runs 1,000 Monte Carlo scenarios to quantify profit uncertainty. |
| **Financial Agent** | Computes cost structure, ROI, and payback period. |
| **Risk Agent** | Decomposes risk into financial, market, and operational components. |
| **Decision Agent** | Synthesizes criteria using AHP weights and TOPSIS distance. |
| **RAMDA Agent** | Produces the final investment score and INVEST / DO NOT INVEST signal. |
| **Strategy Agent** | Generates actionable pricing, branding, promotion, and expansion strategies. |

---

## Screenshots

| Landing Page | Business Assessment Wizard |
|:---:|:---:|
| ![Landing](docs/screenshots/landing.png) | ![Assessment](docs/screenshots/assessment.png) |

| Executive Summary | Decision Journey |
|:---:|:---:|
| ![Summary](docs/screenshots/summary.png) | ![Journey](docs/screenshots/journey.png) |

| Analytics Dashboard | Report |
|:---:|:---:|
| ![Analytics](docs/screenshots/analytics.png) | ![Report](docs/screenshots/report.png) |

---

## Future Work

- **Dark mode** toggle (currently light-only by design).
- **Multi-language** support (i18n).
- **Export to PDF** via a server-side PDF generator (currently HTML download).
- **Historical assessments** saved to a database for trend analysis.
- **Custom scenario comparison** — compare multiple business cases side-by-side.
- **Mobile app** (React Native) for on-the-go decision making.

---

## Tech Stack

| Layer     | Technology                                                                 |
|-----------|----------------------------------------------------------------------------|
| Frontend  | React 18, Vite, TypeScript, TailwindCSS, Framer Motion, shadcn/ui, Recharts, React Hook Form, Zod, TanStack Query, React Router, Lucide Icons |
| Backend   | FastAPI, Pydantic, Uvicorn                                                 |
| AI        | scikit-learn, SHAP, NumPy, Pandas (existing agents — untouched)          |

---

## Design System

- **Primary**: `#15803D` (hover `#166534`)
- **Secondary**: `#22C55E`
- **Accent**: `#10B981`
- **Background**: `#F8FAFC`
- **Card**: `#FFFFFF`
- **Border**: `#E2E8F0`
- **Text**: `#0F172A`
- **Muted**: `#64748B`
- **Success**: `#16A34A` · **Warning**: `#F59E0B` · **Danger**: `#DC2626`
- **Font**: Inter, large spacing, rounded corners, soft shadows.

---

## License

This is a student engineering project. All AI logic remains the intellectual
property of the original authors.
</arg_value>
</write_to_file></tool_call>