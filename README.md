# Machine learning, data science and deep learning

A collection of teaching notebooks covering Python, data preparation, classical machine learning, neural networks and LLM applications. Work from each notebook's own directory so its relative dataset paths resolve.

## Setup

Python 3.13 is the tested baseline. Create an environment outside the source folders or in `.venv`:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-ml.txt
.\.venv\Scripts\python -m ipykernel install --user --name ml-lessons
```

Select that kernel in your notebook editor. Flask, ANN and LLM modules have separate requirements files and should use separate environments. The classical environment does not install TensorFlow or provider SDKs. Some notebooks fetch public datasets on execution; others use the bundled CSV/XLSX files. Run reviewed examples from a fresh kernel to avoid hidden state.

## Topics

| Topic | Location |
|---|---|
| Python, arrays and tables | Python Basics, NumPy.ipynb, Pandas Basic |
| Visualization and preparation | Matplotlib, EDA, EDA & Feature Engineering, Feature Engineering |
| Regression | Linear and Polynomial Regression, Simple and multi linear regression |
| Classification | Logistic, Logistic Regression, naive bayes, Decision Tree, Random Forest, Vector Machines |
| Unsupervised learning | Kmeans, Hierarchial Clustering, Clustering DBSCAN, PCA |
| Image classification and serving | PCA Image Classification, Flask, FlaskDeployment/Flask Deployment |
| Forecasting | Time Series |
| Text classification | nlp |
| Neural networks | nlp/annclassification |
| LLM providers, retrieval and chat | nlp/componentsOflangchain, nlp/llmUsingGroq |

## Worked examples and exercises

The repaired housing regression, Random Forest, spam classifier and churn notebooks contain complete modeling flows. Some historical workbooks contain optional exercises: Machine Learning Playground and the Logistic Regression competition section keep unfinished code in fenced Markdown. Other blank/comment-only exercise cells are marked in their lesson text. Do not interpret these as completed solutions. PCA Image Classification contains the completed digit training/export workflow; the separate PCA workbook is a teaching exercise.

The tiny perceptron and FastAPI practice drafts and duplicate Project notebooks remain local and are outside the proposed publication scope. Already-tracked checkpoints/caches have not been removed from Git by these local fixes.

## Evaluation and artifacts

Fit learned preprocessing only on training data, put it inside cross-validation pipelines, and reserve held-out labels for final metrics. The repaired examples follow this pattern. Scores on small teaching datasets are not evidence of production readiness. Historical Boston housing examples use the supplied CSV only for continuity with the lessons; the dataset contains problematic historical demographic assumptions and should not be used for real housing decisions. Prefer the California housing example for new work.

Generated pipelines, models, databases and derived datasets belong under `artifacts/` or the documented local model path. They are ignored. Generate them from the corresponding training notebook instead of relying on old checked-in pickle files. Load only trusted, locally generated serialized artifacts with matching dependencies.

## Applications and checks

- See `FlaskDeployment/Flask Deployment/README.md` for digit training and the local upload UI.
- See `nlp/annclassification/README.md` for churn training and inference artifacts.
- See each LLM module README and blank `.env.example` for credentials and model configuration.
- For combined checks, install `FlaskDeployment/Flask Deployment/requirements.txt` in the classical environment, then run `python -m pytest tests "FlaskDeployment/Flask Deployment/tests" -q`.
- Run the Groq module tests in its separate environment.

Public website structure, provider model availability and credentials are external dependencies. Offline tests do not establish live API success. No credentials, environment directories or generated model files should be added to source control.
