# Zomato Order Intelligence Platform (capstone)

One reproducible repository for a fictional quick-commerce platform (all data is synthetic, produced by `data/generate_data.py`):
a cleaned and audited order dataset, a delivery-time (ETA) model, a cancellation-risk classifier with a neural challenger, customer segmentation,
anomaly detection and a restaurant recommender, a retrieval-augmented support assistant with guardrails, and a served, monitored, fairness-checked API.

| Part | What | Report |
|---|---|---|
| A | cleaning, split, audit, hypothesis tests | `reports/partA_data_audit.md` |
| B | ETA regression; cancellation risk (rare event, cost threshold, SHAP); PyTorch challenger | `reports/partB_eta_model.md`, `partB_cancel_risk.md`, `partB_neural_challenger.md` |
| C | K-Means + PCA, anomaly detection, item-based recommender | `reports/partC_customer_intelligence.md` |
| D | triage, retrieval, guardrails, evaluation | `reports/partD_support_assistant.md` |
| E | API, gates, monitoring, drift, responsible AI | `reports/partE_serving_and_responsible_ai.md`, `docs/` |

## Environment and the free-path choices I made

- Python 3.12; all packages are pinned in `requirements.txt` (the first line selects the CPU build of PyTorch). Stack used: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, xgboost 3.4.1, torch 2.15.0 (CPU), chromadb 1.5.9, fastapi 0.168.1.
- **Language model: deterministic stub** (keyword rules for triage, the top retrieved policy text returned verbatim for answers, an overlap-based judge). No model could be downloaded where the reports were generated. `USE_LOCAL_MODELS=1` switches to Qwen2.5-0.5B-Instruct, all-MiniLM-L6-v2 and a cross-encoder; **that path was not run for the reported numbers**, so rerunning with it will change the Part D numbers.
- **Embeddings: TF-IDF cosine stand-in** (labelled as such in the Part D report). **Cross-encoder: none**, so retriever row (d) equals row (c). **Vector store: ChromaDB** (in-process, cosine, persisted in the git-ignored `chroma_store/`).
- **Docker: the Dockerfile is written but the image could not be built** (no Docker daemon in the build environment); see `docs/verification_log.md`. The API was run and tested locally with Uvicorn.
- `data/human_grades.json` holds the eight human accuracy grades for Part D. They are **provisional** (see the note in the file): read the eight answers in the Part D report, put in your own grades and rerun `partD_support_assistant.py`.
- Every script fixes seed 42 (the data generator keeps its own seed 2026).

## Reproduce everything (from the repository root, in this order)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.
python data/generate_data.py                       # orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
python scripts/partA_clean_and_audit.py            # cleaned row count 11960; train/test 9568/2392; NumPy vs pandas diff < 1e-6
python scripts/partB_eta.py                        # FINAL lasso_grid_03: test RMSE 5.5811, 62.2% below baseline; model file 0.004 MB
python scripts/partB_cancel.py                     # best CV approach (a) LogReg default; cost-optimal threshold 0.13; SHAP additivity passed
python scripts/partB_neural.py                     # 4,417 parameters both ways; early stopping at epoch 14; MLP does not beat Stage 2
python scripts/partC_customer_intelligence.py      # K=3; z-score F1 1.000; RMSE global-mean 1.1751 vs item-based 1.0055
python scripts/partD_build_index.py                # collection count 18, dimension 153, unit-length check passed
python scripts/partD_support_assistant.py          # triage accuracy, Hit@3/MRR table, threshold 0.25, guardrail and judge tables
python scripts/partE_serving.py                    # gates pass/fail, 200-request latency, drift, fairness, writes docs/ and the Part E report
python tests/api_checks.py                         # ALL API CHECKS PASSED (API == offline predictions to 1e-9, 422 case, refused injection)
python mlops/pipeline_gates.py                     # ALL GATES PASSED (exit status 0)
```

`scripts/partD_support_assistant.py` recreates `prompts/triage_*.txt`, `data/oos_questions.json` and `data/support_config.json`.
The generated data files, splits, models and reports are committed, so each step can also be inspected without rerunning it.

## Run the API

```bash
export PYTHONPATH=.
python scripts/partD_build_index.py                # builds chroma_store/ (needed only by /support/ask)
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl localhost:8000/health                         # {"status":"ok"}
```
Endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Interactive docs at `/docs`.
Example body for the two predict endpoints: `{"restaurant_id": 12, "order_ts": "2026-03-04 20:15", "city": "Pune", "items": 3, "order_value_inr": 640, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "cod", "promo_used": 0}`.

## Layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/         generator, generated files, train/test splits (raw and imputed), oos_questions.json, support_config.json, human_grades.json
src/          cleaning.py  features.py  modeling.py  utils.py
scripts/      partA_*  partB_eta / cancel / neural  partC_*  partD_build_index / support_assistant  partE_serving
reports/      the seven part reports (Markdown)
experiments/  experiment_log.csv
models/       eta_pipeline.joblib  cancel_pipeline.joblib  cancel_threshold.json  cancel_mlp.pt   (each far below 25 MB)
prompts/      triage_zero_shot.txt  triage_few_shot.txt  rag_answer.txt  judge_rubric.txt
app/          main.py (FastAPI), llm.py, rag.py, support.py
guardrails/   input_guard.py  output_guard.py
mlops/        pipeline_gates.py  monitoring.py  drift.py
tests/        api_checks.py
docs/         verification_log.md  model_card_eta.md  model_card_cancel_risk.md  decisions.md
```
`logs/predictions.jsonl` (written when the API runs) and `chroma_store/` are git-ignored on purpose.

## Data dictionary

`orders.csv` (raw, deliberately dirty; 12,400 rows):

| column | meaning |
|---|---|
| order_id | order identifier |
| customer_id | joins to `customers.csv` |
| restaurant_id | joins to `restaurants.csv` |
| order_ts | order time as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| city | inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items (some impossible zeros) |
| order_value_inr | basket value in rupees; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance (some missing, some negative) |
| prep_time_min | kitchen preparation time (some missing) |
| rider_load | orders already assigned to the rider (some missing) |
| weather | clear, rain, heavy_rain, or the text `NA` |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (a leak, removed from the models) |

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments, used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); a separate rating panel, `user_id` is not the `customer_id` of `customers.csv`.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account); 600 tickets.
- `help_center.json`, `golden_set.json`: 18 policy documents (doc_id, text) and 16 questions with the expected_doc_id that answers each.
- `anomaly_truth.csv`: order_id of the 120 orders with an injected abnormal basket; used only to score anomaly detectors in Part C.
- Part A outputs: `train.csv`, `test.csv` (cleaned, with missing values, outlier flag added), `train_imputed.csv`, `test_imputed.csv`.
