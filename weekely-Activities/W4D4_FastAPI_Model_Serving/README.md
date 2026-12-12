# W4D4 – FastAPI Model Serving Endpoint

A beginner-friendly example that trains a Scikit-Learn regression model and serves predictions through FastAPI.

## Project structure

- `train/train_model.py` – trains a Linear Regression model on Scikit-Learn's Diabetes dataset and saves it.
- `app/model.py` – loads the saved model.
- `app/schemas.py` – validates request and response data with Pydantic.
- `app/main.py` – exposes `/` and `/predict` endpoints.
- `tests/test_api.py` – tests the API.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Train the model

Run from the project root:

```bash
python train/train_model.py
```

This creates `model/model.pkl`. The model file is ignored by Git; generate it locally using the training script.

## Start the API

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the endpoints in Swagger UI.

## Example request

Send a POST request to `/predict`:

```json
{
  "features": [0.038, 0.050, 0.062, 0.022, -0.044, -0.034, -0.043, -0.003, 0.019, -0.018]
}
```

Example response shape (the numeric value depends on the trained model):

```json
{
  "prediction": 150.25
}
```

The Diabetes dataset has 10 numeric input features. The API returns a regression estimate, not a medical diagnosis.


## Notes

- The model is loaded once when the API module starts, not on every request.
- Pydantic validates that exactly 10 numeric features are supplied.
- For production, pin dependency versions, add authentication, logging, monitoring, and deployment configuration.
