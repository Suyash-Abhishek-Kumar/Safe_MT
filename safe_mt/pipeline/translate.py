"""Stage 1: a small MT model drafts N candidate translations.

Model-backed translators import their heavy dependencies lazily, so the rest
of the package (and CI) runs without torch or transformers installed.
"""

from __future__ import annotations

from typing import Protocol

# FLORES-200 codes used by NLLB and IndicTrans2.
FLORES_CODES = {"en": "eng_Latn", "hi": "hin_Deva", "ta": "tam_Taml"}


class Translator(Protocol):
    def translate(self, source: str, src_lang: str, tgt_lang: str, n: int = 1) -> list[str]:
        """Return up to ``n`` candidate translations of ``source``."""
        ...


class FixedTranslator:
    """Returns pre-set candidates. For tests and for demos without a GPU."""

    def __init__(self, candidates: list[str]):
        self.candidates = list(candidates)

    def translate(self, source: str, src_lang: str, tgt_lang: str, n: int = 1) -> list[str]:
        return self.candidates[:n]


class NLLBTranslator:
    """NLLB-200 via Hugging Face transformers (sampling N candidates).

    Not exercised in CI. Run on the Google GPU or the Mac after
    ``pip install -r requirements-models.txt``. Check the model licence
    (NLLB-200 is CC-BY-NC 4.0) before any non-research use.
    """

    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M",
                 device: str | None = None, temperature: float = 0.8, max_new_tokens: int = 256):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # lazy import
        import torch

        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self._tokenizers: dict[str, object] = {}
        self._AutoTokenizer = AutoTokenizer
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        self.model.eval()

    def _tokenizer(self, src_code: str):
        if src_code not in self._tokenizers:
            self._tokenizers[src_code] = self._AutoTokenizer.from_pretrained(self.model_name, src_lang=src_code)
        return self._tokenizers[src_code]

    def translate(self, source: str, src_lang: str, tgt_lang: str, n: int = 1) -> list[str]:
        import torch

        tok = self._tokenizer(FLORES_CODES[src_lang])
        inputs = tok(source, return_tensors="pt").to(self.device)
        gen_kwargs = dict(
            forced_bos_token_id=tok.convert_tokens_to_ids(FLORES_CODES[tgt_lang]),
            max_new_tokens=self.max_new_tokens,
            num_return_sequences=n,
        )
        if n > 1:
            gen_kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            gen_kwargs.update(num_beams=4)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        texts = tok.batch_decode(out, skip_special_tokens=True)
        # Sampling can repeat a candidate; keep order, drop exact duplicates.
        seen: set[str] = set()
        return [t for t in texts if not (t in seen or seen.add(t))]


class IndicTrans2Translator:
    """Placeholder for IndicTrans2 (distilled ~200M).

    IndicTrans2 needs its own pre- and post-processing (IndicTransToolkit).
    To be wired by Person B once the Week 1 speed test picks the model.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("IndicTrans2 is not wired yet; use NLLBTranslator for now.")

    def translate(self, source: str, src_lang: str, tgt_lang: str, n: int = 1) -> list[str]:
        raise NotImplementedError
