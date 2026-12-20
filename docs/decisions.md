# Decision records and risk register

## DR-1: exclude `prep_time_min` from the models
- **Context:** the actual kitchen time of an order is strongly related to delivery time but is only observed once the food is ready, after the estimate and the risk flag must already be shown.
- **Decision:** exclude it; use the restaurant's historical `avg_prep_min` instead. `rider_load` is kept because it is known at dispatch.
- **Consequence:** a little accuracy is traded for a model that can really be served; ETA RMSE is still 5.58 min against a much larger baseline. `prep_time_min` is still monitored for drift as a data input.

## DR-2: serve the logistic-regression cancel model with a cost-based threshold (0.13)
- **Context:** XGBoost, a random forest, SMOTE and a PyTorch network were compared; the best cross-validated PR-AUC was a near-tie within one fold standard deviation, and the network did not beat the linear model on the test set.
- **Decision:** serve the simplest model (logistic regression), with the threshold chosen on training out-of-fold predictions from the INR 120 / INR 15 costs.
- **Consequence:** cheap, explainable, tiny artefact (a few kB) and no PyTorch needed at serving; lower recall than a tuned tree might reach, to be revisited when more data arrives.

## DR-3: free fallbacks for the language-model parts
- **Context:** the Hugging Face hub was not reachable where the reports were generated, so no embedding model, cross-encoder or small language model could be downloaded.
- **Decision:** use the deterministic stub, a TF-IDF dense stand-in and no re-ranker, selectable back to real models with `USE_LOCAL_MODELS=1`.
- **Consequence:** the assistant answers by returning the retrieved policy text verbatim; retrieval quality is lower for paraphrased questions (see Part D failure analysis) and all Part D numbers describe the stub.

## DR-4: log no identifiers
- **Context:** prediction logs are needed for monitoring but personal data in logs creates risk.
- **Decision:** logs store only timestamp, model version, endpoint, prediction, confidence and latency: no request body, no customer or order id, no pseudonym.
- **Consequence:** per-customer debugging is not possible from logs; if it becomes necessary use salted-hash pseudonyms with a separate key store and a retention limit.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| input drift (new city, monsoon, longer distances) | medium | ETA and risk quality fall | weekly KS/PSI report; retrain when PSI > 0.2 on a model feature |
| silent training-serving skew | low | wrong predictions | `build_features` is the first pipeline step; API test compares API and offline outputs to 1e-9 |
| prompt injection or data exposure through the assistant | medium | leaked data, wrong refunds | two-level input guard, output masking, similarity refusal |
| unfair burden on a city or on cash-on-delivery customers | medium | complaints, regulatory exposure | per-city fairness table each release; action limited to a confirmation contact |
| untrusted model file loaded | low | arbitrary code execution | load only files built by this repository; hashes recorded |
| synthetic-data optimism | high | real performance lower | shadow-run on real traffic before any decision depends on it |
