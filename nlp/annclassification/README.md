# Customer churn ANN

Use Python 3.13, create a dedicated virtual environment and install `requirements.txt`. Run `experiments.ipynb` from this folder. The supplied Churn_Modelling.csv provides the tutorial data; identifier/name columns are excluded from modeling.

The notebook makes stratified train/validation/test splits. Encoders and scaling are fitted only on training data. Early stopping uses validation loss; the test set is reserved for final evaluation. It trains up to 30 epochs and reports classification metrics and ROC AUC. No deployment-readiness claim follows from this tutorial dataset.

Generated `artifacts/churn_preprocessor.joblib` and `artifacts/churn_model.keras` form one inference pair: transform raw rows with the saved preprocessor, then call the model on float32 features. Use both artifacts from the same run and the same dependency versions. The notebook verifies this round trip. Old separate encoder/scaler pickle files are not used; never load untrusted serialized objects.
