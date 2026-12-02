# CourseCompass

CourseCompass is a web app that recommends new courses based on ones you have already taken. You can compare algorithms, adjust their settings, and see recommendations ranked by score.

## Tech stack

- Streamlit and Streamlit AgGrid for the interface.
- pandas and NumPy for data processing.
- scikit-learn for K-means and PCA, scikit-surprise for KNN and NMF, and TensorFlow/Keras for embedding-based models.

## Architecture

| Path | Purpose |
| --- | --- |
| [`recommender_app.py`](recommender_app.py) | Lets users browse the catalog, select courses, configure models, and view results. |
| [`backend.py`](backend.py) | Loads data, records course selections, trains models, and generates recommendations. |
| [`data/`](data/) | Contains the course catalog, ratings, bag-of-words features, and a precomputed similarity matrix as CSV files. |
| [`models/`](models/) | Stores trained models and supporting files in `.pkl` and `.keras` formats. |

The interface calls the recommendation engine directly. Each request records the selected courses under a new user ID in `data/ratings.csv` and returns the highest-scoring courses. You can set the result limit to 5, 10, or 20.

## Run locally

From the repository root, create a virtual environment with Python 3.13.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the dependencies and start the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run recommender_app.py
```

Open [http://localhost:8501](http://localhost:8501).

## Usage

1. Select at least one course you have already taken.
2. Choose an algorithm, a score threshold, and the number of recommendations. For a first run, choose **Course Similarity**.
3. Use **Train Model** to generate or update model files. **Course Similarity** and **User Profile** use the CSV files directly. **Clustering** and **Regression with Embedding Features** require training before first use.
4. Select **Recommend New Courses** to see the results.

Embedding-based models only generate predictions for users included in their training data. Because the interface creates a new user ID for each request, these models return an empty result through the current interface.
