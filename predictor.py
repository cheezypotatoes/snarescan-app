"""SnareScanModel: a small wrapper so the DistilBERT model can be used like

    model = SnareScanModel.load("jorgeMac1223/snarescan-distilbert")
    model.predict(["email text", ...])        # -> ["phishing", "legitimate", ...]
    model.predict_proba(["email text", ...])  # -> [0.98, 0.02, ...]  (phishing probability)

Hugging Face models don't have .predict() themselves; this class adds it.
"""
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SnareScanModel:
    def __init__(self, tokenizer, model, info=None, max_length=512, threshold=0.5):
        self.tokenizer = tokenizer
        self.model = model
        self.info = info or {}
        self.max_length = max_length
        self.threshold = threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()

    @classmethod
    def load(cls, source, token=None, **kwargs):
        """source = a local folder path or a Hugging Face Hub repo id."""
        is_local = Path(source).is_dir()
        hub_kwargs = {} if is_local else {"token": token}
        tokenizer = AutoTokenizer.from_pretrained(source, **hub_kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(source, **hub_kwargs)

        info = {}
        try:
            if is_local:
                path = Path(source) / "model_info.json"
            else:
                from huggingface_hub import hf_hub_download
                path = Path(hf_hub_download(source, "model_info.json", token=token))
            info = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass  # optional file
        return cls(tokenizer, model, info, **kwargs)

    @staticmethod
    def join_email(subject, body):
        """Same input format used in training: subject + ' ' + body."""
        return f"{str(subject).strip()} {str(body).strip()}".strip()

    def predict_proba(self, texts, batch_size=16):
        """Phishing probability (0-1) for each text."""
        if isinstance(texts, str):
            texts = [texts]
        probs = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            enc = self.tokenizer(batch, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
        return probs

    def predict(self, texts, threshold=None):
        """'phishing' or 'legitimate' for each text."""
        t = self.threshold if threshold is None else threshold
        return ["phishing" if p >= t else "legitimate" for p in self.predict_proba(texts)]

    def n_tokens(self, text):
        return len(self.tokenizer(text, truncation=False)["input_ids"])
