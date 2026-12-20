# SnareScan – Streamlit app

Phishing email classifier demo using the fine-tuned DistilBERT model from `SnareScan_DistilBERT_final.ipynb`.

## Files

| file | what it is |
|---|---|
| `app.py` | the Streamlit app |
| `predictor.py` | `SnareScanModel` wrapper: loads the model from Hugging Face and gives it `model.predict()` |
| `requirements.txt` | Python packages (CPU-only PyTorch, smaller and faster to install) |
| `.streamlit/secrets.toml.example` | where to put the Hugging Face model name |
| `.gitignore` | keeps the 255 MB model file out of GitHub |

## Step 1 – Upload the model to Hugging Face Hub (once)

The model folder is on Google Drive at `MyDrive/SnareScan_Project/snarescan_model/`.
`model.safetensors` is 255 MB, over GitHub's 100 MB limit, so it goes on Hugging Face instead.

1. Create a free account at huggingface.co → **Settings → Access Tokens** → new token with **Write** access.
2. In Google Colab:

```python
from google.colab import drive
drive.mount('/content/drive')

!pip -q install huggingface_hub
from huggingface_hub import login, upload_folder
login()   # paste the write token
upload_folder(
    folder_path="/content/drive/MyDrive/SnareScan_Project/snarescan_model",
    repo_id="jorgeMac1223/snarescan-distilbert",
    repo_type="model",
    ignore_patterns=["training_args.bin"],
)
```

## Step 2 – Run locally

```bash
pip install -r requirements.txt
```

Then either:
- **Local model:** download the `snarescan_model` folder from Drive and put it next to `app.py`, or
- **Hub model:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set your repo id.

```bash
streamlit run app.py
```

## Step 3 – Deploy on Streamlit Community Cloud

1. Push this folder to GitHub (the model is excluded by `.gitignore`).
2. On share.streamlit.io → **Create app** → pick the repo, main file `app.py`.
3. No secrets are needed: the app downloads `jorgeMac1223/snarescan-distilbert` by default.
   To use a different model, add it under **Advanced settings → Secrets**:
   ```toml
   SNARESCAN_MODEL = "jorgeMac1223/snarescan-distilbert"
   ```
   (add `HF_TOKEN = "hf_..."` only if the Hugging Face repo is private)
4. Deploy. The first start downloads the model (about 30 seconds), then it's cached.

## Features

- **Check one email:** subject + body, phishing probability, and a warning-sign checklist
  (urgency, credential requests, suspicious links, placeholders). The checklist is rule-based and separate
  from the model; it warns when the model and the warning signs disagree.
- **Check a CSV file:** batch predictions; if the CSV has a `label` column, shows accuracy, F1 and a
  confusion matrix. Good for testing on real phishing emails from other sources.
- **About the model:** held-out test scores from `model_info.json`, plus an honest note on what they mean.
