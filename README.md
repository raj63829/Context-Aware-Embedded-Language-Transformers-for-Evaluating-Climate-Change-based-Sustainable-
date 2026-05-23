# 🌿 Climate SDG ML Platform

**Context-Aware Embedded Language Transformers for Evaluating Climate Change Based Sustainable Development Goals**

A college-level Django + Machine Learning web application that trains, evaluates, and deploys multiple NLP classifiers on a 5,000-record climate dataset, with a full analytics dashboard.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **5 ML Algorithms** | Logistic Regression, Naive Bayes, SVM, Random Forest, Gradient Boosting |
| **2 Prediction Targets** | Relation Type (causes/triggers/…) · Risk Category (Crop Failure/…) |
| **Full Metrics** | Accuracy, Precision, Recall, F1-Score (weighted) |
| **Confusion Matrix** | Auto-generated Seaborn heatmap saved as PNG |
| **Model Comparison** | Grouped bar charts + multi-line performance graph |
| **Dashboard Charts** | Doughnut, bar, histogram, location bar via Chart.js |
| **Prediction Interface** | Run real-time inference with confidence score |
| **Auth System** | Register / Login / Logout |
| **Admin Panel** | Full Django admin for all models |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- The `climate_change_sdg_dataset_5000.csv` in the `dataset/` folder

### Option A — Automated setup
```bash
python setup_and_run.py
```
This installs all dependencies, runs migrations, creates an admin user, and starts the server.

### Option B — Manual setup
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Apply database migrations
python manage.py migrate

# 3. Create a superuser
python manage.py createsuperuser

# 4. Start the development server
python manage.py runserver
```

Then open **http://127.0.0.1:8000/**

---

## 📁 Project Structure

```
climate_sdg_project/
│
├── manage.py                   # Django management CLI
├── requirements.txt            # Python dependencies
├── setup_and_run.py            # One-click setup script
├── README.md
│
├── climate_sdg_project/        # Django project configuration
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── climate_app/                # Main application
│   ├── models.py               # DB models: ClimateData, TrainedModel, Prediction
│   ├── views.py                # All view functions
│   ├── urls.py                 # URL routing
│   ├── forms.py                # TrainModelForm, PredictionForm
│   ├── admin.py                # Django admin registrations
│   │
│   ├── ml_models/
│   │   └── ml_engine.py        # Training, inference, dataset stats
│   │
│   └── templates/climate_app/
│       ├── base.html           # Sidebar layout
│       ├── landing.html        # Public landing page
│       ├── login.html / register.html
│       ├── dashboard.html      # Dataset charts + best models
│       ├── train.html          # Model training form
│       ├── model_list.html     # Comparison table + charts
│       ├── model_detail.html   # Per-model metrics + confusion matrix
│       └── predict.html        # Inference interface
│
├── dataset/
│   └── climate_change_sdg_dataset_5000.csv
│
└── trained_models/             # Saved .pkl files (auto-created)
```

---

## 🔬 ML Pipeline

```
CSV Dataset (5,000 records)
         │
         ▼
  Feature Engineering
  text + entity_1 + entity_2 + location + solution
         │
         ▼
  TF-IDF Vectorizer
  (unigrams + bigrams, max 5,000 features, sublinear_tf)
         │
         ▼
  80/20 Stratified Split
         │
     ┌───┴───┐
  Train     Test
     │           │
     ▼           ▼
  Classifier   Evaluate
  (chosen)     Accuracy / Precision / Recall / F1
                    │
                    ▼
             Confusion Matrix PNG
                    │
                    ▼
             Save .pkl artefacts
```

### Dataset Columns Used

| Column | Role |
|--------|------|
| `text` | Primary text feature |
| `entity_1` | Climate metric (e.g. CO2 Emissions) |
| `entity_2` | Climate event (e.g. Wildfire) |
| `location` | Geographic context |
| `solution` | Mitigation approach |
| `relation` | **Target A** — 6 classes |
| `risk` | **Target B** — 8 classes |

---

## 📊 Pages

| URL | Description |
|-----|-------------|
| `/` | Landing page |
| `/dashboard/` | Dataset overview with 4 Chart.js visualisations |
| `/train/` | Configure and train a new ML model |
| `/models/` | Compare all trained models — table + bar/line charts |
| `/models/<id>/` | Per-model detail — metrics, radar chart, confusion matrix |
| `/predict/` | Run inference on custom text |
| `/admin/` | Django admin panel |

---

## 🧪 Technologies

| Layer | Library / Tool |
|-------|---------------|
| Web Framework | Django 4.2 |
| ML | scikit-learn |
| NLP / Features | TF-IDF (scikit-learn) |
| Data | pandas, numpy |
| Visualisation (server) | matplotlib, seaborn |
| Visualisation (browser) | Chart.js 4 |
| Database | SQLite |
| Frontend | Bootstrap 5 + Bootstrap Icons |
| Model Persistence | joblib |

---

## 🎓 Academic Notes

This project implements a simplified version of the architecture described in the research paper
*"Context-Aware Embedded Language Transformers for Evaluating Climate Change based Sustainable Development Goals"*.

| Paper Component | This Project |
|----------------|-------------|
| RoBERTa / BERT | TF-IDF (bigrams) |
| GCN | NetworkX (conceptual) |
| Multi-head Attention | Gradient Boosting ensemble |
| Ontology Graph | Django DB relations |
| Deep Learning | scikit-learn classifiers |

The simplified approach preserves all educational concepts (NLP, classification, evaluation, knowledge representation) while remaining implementable in a standard college lab environment.

---

## 🔑 Default Credentials (dev only)

| Field | Value |
|-------|-------|
| Username | `admin` |
| Password | `admin123` |

> **Change these before any non-local deployment.**
