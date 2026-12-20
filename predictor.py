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

    def _logits(self, texts, batch_size=16):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            enc = self.tokenizer(batch, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out.append(self.model(**enc).logits.float().cpu())
        return torch.cat(out) if out else torch.empty(0, 2)

    @property
    def temperature(self):
        """Calibration temperature from model_info.json (1.0 = raw model scores)."""
        return float(self.info.get("temperature", 1.0))

    def predict_proba(self, texts, batch_size=16):
        """Calibrated phishing probability (0-1) for each text."""
        return torch.softmax(self._logits(texts, batch_size) / self.temperature, dim=-1)[:, 1].tolist()

    def margin_to_proba(self, margin):
        """Logit margin (phishing - legitimate) -> calibrated phishing probability."""
        return float(torch.sigmoid(torch.tensor(margin / self.temperature)))

    def predict(self, texts, threshold=None):
        """'phishing' or 'legitimate' for each text."""
        t = self.threshold if threshold is None else threshold
        return ["phishing" if p >= t else "legitimate" for p in self.predict_proba(texts)]

    def n_tokens(self, text):
        return len(self.tokenizer(text, truncation=False)["input_ids"])

    def explain(self, text, max_words=200, batch_size=32):
        """Which words pushed the model toward phishing?

        Leave-one-word-out: remove each word, re-run the model, and measure how much the
        phishing score drops. The score is the logit margin (phishing logit - legitimate logit),
        not the probability, because probabilities sit at ~0% or ~100% and barely move.
        Positive impact = the word pushed toward phishing; negative = toward legitimate.
        Returns (base_margin, [(word, impact), ...]) in the original word order.
        """
        words = text.split()
        if not words:
            return 0.0, []
        margin = lambda lg: (lg[:, 1] - lg[:, 0]).tolist()
        base = margin(self._logits([text]))[0]
        n = min(len(words), max_words)  # long emails: only the first max_words are explained
        variants = [" ".join(words[:i] + words[i + 1:]) for i in range(n)]
        without = margin(self._logits(variants, batch_size))
        impacts = [base - m for m in without] + [0.0] * (len(words) - n)
        return base, list(zip(words, impacts))
