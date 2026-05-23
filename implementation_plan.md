# Implementation Plan - Climate SDG ML platform Upgrade

This plan details the upgrade of the **Climate SDG ML Platform** to satisfy 100% of the core architecture requirements for a premium college-level project.

---

## Proposed Features & Upgrades

### 1. NLTK Text Preprocessing
- **Goal**: Implement tokenization, stopword removal, and lemmatization using the NLTK library during training and inference.
- **Details**:
  - Add `nltk` to [requirements.txt](file:///c:/Users/rajsh/Desktop/climate_sdg_project/requirements.txt).
  - Create a robust `preprocess_text` utility in [ml_engine.py](file:///c:/Users/rajsh/Desktop/climate_sdg_project/climate_app/ml_models/ml_engine.py) that handles downloads of NLTK assets silently (like `punkt`, `stopwords`, and `wordnet`).
  - Preprocess inputs in both `load_dataset` (training) and `predict` (inference).

### 2. Custom spaCy-like Entity Extraction (NER)
- **Goal**: Implement an entity extraction pipeline to dynamically parse sentences into:
  - **Entity 1** (Solution or Metric)
  - **Entity 2** (Event)
  - **Location**
- **Details**:
  - Create an NLP parsing helper in `ml_engine.py` using grammar-based POS tag matching or custom regex rule matching based on NLTK noun-phrases to simulate a highly professional custom Named Entity Recognition (NER) system.

### 3. NetworkX Knowledge Graph
- **Goal**: Generate a directed semantic knowledge graph representing relationships between solutions, metrics, events, and risks in the climate dataset.
- **Details**:
  - Add `networkx` to [requirements.txt](file:///c:/Users/rajsh/Desktop/climate_sdg_project/requirements.txt).
  - Create a `generate_knowledge_graph` utility in `ml_engine.py` using Matplotlib and NetworkX to generate a high-resolution, beautifully styled graph visualization (saved in `media/knowledge_graph.png`).
  - Add a dedicated **Knowledge Graph** `/knowledge-graph/` view and sidebar navigation link to display the visual graph along with search, filter, and edge exploration tables.

### 4. Dataset Upload Module
- **Goal**: Allow users to dynamically upload new CSV datasets to seed the database and train models on fresh data.
- **Details**:
  - Create a new `/upload-dataset/` view and templates.
  - Parse uploaded CSV records to automatically populate/sync with the SQLite `ClimateData` table.
  - Dynamically set the active dataset path in the session.
  - Provide a sample CSV file download.

### 5. Dynamic SDG Prediction Mapping
- **Goal**: Dynamically map the predicted risk categories and relations to concrete Sustainable Development Goals (SDG-13, SDG-6, SDG-3, SDG-7, SDG-15).
- **Details**:
  - If predicted risk is `Water Shortage` -> `SDG-6: Clean Water and Sanitation`.
  - If predicted risk is `Disease Spread`, `Respiratory Illness`, `Health Emergency`, or `Malnutrition` -> `SDG-3: Good Health and Well-being`.
  - If predicted risk is `Energy Crisis` -> `SDG-7: Affordable and Clean Energy`.
  - If predicted risk is `Biodiversity Loss` or `Habitat Destruction` -> `SDG-15: Life on Land`.
  - Otherwise -> `SDG-13: Climate Action`.

### 6. Climate Report Upload & Analysis
- **Goal**: Analyze entire climate report text files and compile an aggregate structured prediction.
- **Details**:
  - Create a `/analyze-report/` view that allows users to upload report text files.
  - The system will split the text into sentences, run them through the NLP and prediction pipeline, and render an analysis dashboard summarizing the distribution of relations, risks, and SDGs found in the report.

### 7. Generated Reports Export
- **Goal**: Allow users to export predicted results as downloadable formatted text summaries or PDF summaries.
- **Details**:
  - Add "Export Report" utility on the prediction result card to download a clean, structured analysis document.

---

## Proposed Changes

### Configuration & Packages
#### [MODIFY] [requirements.txt](file:///c:/Users/rajsh/Desktop/climate_sdg_project/requirements.txt)
- Add `nltk` and `networkx`.

---

### Machine Learning Core
#### [MODIFY] [ml_engine.py](file:///c:/Users/rajsh/Desktop/climate_sdg_project/climate_app/ml_models/ml_engine.py)
- Incorporate NLTK text preprocessing.
- Implement Custom Entity Extraction helper.
- Implement NetworkX graph visualization builder.

---

### Django Backend (Views & Navigation)
#### [MODIFY] [views.py](file:///c:/Users/rajsh/Desktop/climate_sdg_project/climate_app/views.py)
- Add `dataset_upload`, `knowledge_graph`, `analyze_report`, and `export_prediction` views.

#### [MODIFY] [urls.py](file:///c:/Users/rajsh/Desktop/climate_sdg_project/climate_app/urls.py)
- Add new endpoints for the upload, graph, report analysis, and export features.

---

### Templates & Interfaces
#### [MODIFY] [base.html](file:///c:/Users/rajsh/Desktop/climate_sdg_project/climate_app/templates/climate_app/base.html)
- Integrate navbar links for **Knowledge Graph**, **Dataset Upload**, and **Analyze Report**.

#### [NEW] `upload_dataset.html`
- A premium, interactive form to upload custom CSV files and view active datasets.

#### [NEW] `knowledge_graph.html`
- A premium workspace displaying the high-resolution NetworkX graph, node listing, and relation table with a search bar.

#### [NEW] `analyze_report.html`
- Form to upload a climate document, along with visual cards/charts summarizing the findings (risks, entities, and SDGs).

#### [MODIFY] [predict.html](file:///c:/Users/rajsh/Desktop/climate_sdg_project/climate_app/templates/climate_app/predict.html)
- Add report exporting button on prediction success and show extracted entities (Entity 1, Entity 2, Location) and dynamic SDG mapping values.

---

## Verification Plan

### Automated Verification
- Verify code compilation and startup:
  ```bash
  python manage.py check
  ```
- Run tests:
  ```bash
  python manage.py test
  ```

### Manual Verification
- Deploy locally, navigate to sidebar, upload dataset, check graph generation, analyze an uploaded report, run individual predictions, and download exported text reports.
