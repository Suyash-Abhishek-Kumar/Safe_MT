"""Stage 1: a small MT model drafts N candidate translations.

Two backends, both run with Hugging Face ``transformers``:

* ``nllb``: ``facebook/nllb-200-distilled-600M`` (CC-BY-NC 4.0, research use,
  not gated). The default, because it downloads without any sign-up.
* ``indictrans2``: ``ai4bharat/indictrans2-en-indic-dist-200M`` (MIT licence,
  but gated on Hugging Face: accept its conditions once and log in with
  ``huggingface-cli login``). Needs ``IndicTransToolkit`` and runs the model's
  own code (``trust_remote_code=True``).

Model-backed translators import their heavy dependencies lazily, so the rest
of the package (and CI) runs without torch or transformers installed.

Every translator has ``translate`` (one sentence) and ``translate_batch``
(many sentences, faster on a GPU). ``n == 1`` means one beam-search output,
which is what the chrF++ baseline uses; ``n > 1`` means N sampled candidates.
"""

from __future__ import annotations

import time
from typing import Any, Protocol

# FLORES-200 codes used by NLLB and IndicTrans2.
FLORES_CODES = {"en": "eng_Latn", "hi": "hin_Deva", "ta": "tam_Taml"}

DEFAULT_MODELS = {
    "nllb": "facebook/nllb-200-distilled-600M",
    "indictrans2": "ai4bharat/indictrans2-en-indic-dist-200M",
}


class Translator(Protocol):
    def translate(self, source: str, src_lang: str, tgt_lang: str, n: int = 1) -> list[str]:
        """Return up to ``n`` candidate translations of ``source``."""
        ...


def dedupe(texts: list[str]) -> list[str]:
    """Drop exact repeats (sampling can repeat a candidate), keeping order."""
    seen: set[str] = set()
    return [t for t in texts if not (t in seen or seen.add(t))]


class FixedTranslator:
    """Returns pre-set candidates. For tests and for demos without a GPU."""

    def __init__(self, candidates: list[str]):
        self.candidates = list(candidates)

    def translate(self, source: str, src_lang: str, tgt_lang: str, n: int = 1) -> list[str]:
        return self.candidates[:n]

    def translate_batch(self, sources: list[str], src_lang: str, tgt_lang: str, n: int = 1) -> list[list[str]]:
        return [self.translate(s, src_lang, tgt_lang, n) for s in sources]


def pick_device(device: str | None = None) -> str:
    """``cuda`` on the Google GPU, ``mps`` on the Mac, else ``cpu``."""
    if device:
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    """Wait for queued GPU work so wall-clock timings are honest."""
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def device_info(device: str) -> dict[str, Any]:
    """What ran the model, for the timing table."""
    import torch

    info: dict[str, Any] = {"device": device, "torch": torch.__version__}
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return info


def _dtype_kwarg(dtype: Any) -> dict[str, Any]:
    """transformers 4.56+ calls it ``dtype``; older versions ``torch_dtype``."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


class _HFSeq2Seq:
    """Shared loading, timing and generation for the two backends."""

    backend = "hf"

    def __init__(self, model_name: str, device: str | None = None, temperature: float = 0.8,
                 top_p: float = 1.0, num_beams: int = 4, max_new_tokens: int = 256,
                 half: bool | None = None, seed: int | None = 1234, trust_remote_code: bool = False):
        from transformers import AutoModelForSeq2SeqLM  # lazy import
        import torch

        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.device = pick_device(device)
        # fp16 halves memory and time on the GPU; keep fp32 on CPU and the Mac.
        self.half = (self.device == "cuda") if half is None else half
        dtype = torch.float16 if self.half else torch.float32

        t0 = time.perf_counter()
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, trust_remote_code=trust_remote_code, **_dtype_kwarg(dtype)
        ).to(self.device)
        self.model.eval()
        sync(self.device)
        self.load_seconds = time.perf_counter() - t0
        #: seconds spent inside ``generate`` (the "GPU seconds" of the plan)
        self.generate_seconds = 0.0

    def _gen_kwargs(self, n: int) -> dict[str, Any]:
        kw: dict[str, Any] = dict(max_new_tokens=self.max_new_tokens)
        if n > 1:
            kw.update(do_sample=True, temperature=self.temperature, top_p=self.top_p, num_return_sequences=1)
        else:
            kw.update(num_beams=self.num_beams, num_return_sequences=1)
        return kw

    def _generate(self, inputs: Any, **kwargs: Any) -> Any:
        import torch

        sync(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        sync(self.device)
        self.generate_seconds += time.perf_counter() - t0
        return out

    def _seed(self) -> None:
        if self.seed is not None:
            from transformers import set_seed

            set_seed(self.seed)

    def translate(self, source: str, src_lang: str, tgt_lang: str, n: int = 1) -> list[str]:
        return self.translate_batch([source], src_lang, tgt_lang, n=n)[0]

    def translate_batch(self, sources: list[str], src_lang: str, tgt_lang: str, n: int = 1) -> list[list[str]]:
        """Translate many sentences. Each source is repeated ``n`` times in the
        batch, so the i-th group of ``n`` outputs belongs to source i."""
        if not sources:
            return []
        self._seed()
        expanded = [s for s in sources for _ in range(max(n, 1))]
        texts = self._run(expanded, src_lang, tgt_lang, n)
        k = max(n, 1)
        return [dedupe(texts[i * k:(i + 1) * k]) for i in range(len(sources))]

    def _run(self, sources: list[str], src_lang: str, tgt_lang: str, n: int) -> list[str]:
        raise NotImplementedError


class NLLBTranslator(_HFSeq2Seq):
    """NLLB-200 (distilled 600M by default).

    Licence: CC-BY-NC 4.0; the model card calls it a research model, not for
    production. Fine for this academic project; not for commercial use.
    """

    backend = "nllb"

    def __init__(self, model_name: str = DEFAULT_MODELS["nllb"], **kwargs: Any):
        super().__init__(model_name, **kwargs)
        from transformers import AutoTokenizer

        self._AutoTokenizer = AutoTokenizer
        self._tokenizers: dict[str, Any] = {}

    def _tokenizer(self, src_code: str) -> Any:
        if src_code not in self._tokenizers:
            self._tokenizers[src_code] = self._AutoTokenizer.from_pretrained(self.model_name, src_lang=src_code)
        return self._tokenizers[src_code]

    def _run(self, sources: list[str], src_lang: str, tgt_lang: str, n: int) -> list[str]:
        tok = self._tokenizer(FLORES_CODES[src_lang])
        inputs = tok(sources, return_tensors="pt", padding=True, truncation=True).to(self.device)
        out = self._generate(
            inputs,
            forced_bos_token_id=tok.convert_tokens_to_ids(FLORES_CODES[tgt_lang]),
            **self._gen_kwargs(n),
        )
        return [t.strip() for t in tok.batch_decode(out, skip_special_tokens=True)]


def _load_indic_processor() -> Any:
    try:
        from IndicTransToolkit.processor import IndicProcessor  # as on the model card
    except ImportError:
        try:
            from IndicTransToolkit import IndicProcessor
        except ImportError as exc:  # pragma: no cover - depends on the machine
            raise ImportError(
                "IndicTrans2 needs IndicTransToolkit: pip install IndicTransToolkit"
            ) from exc
    return IndicProcessor(inference=True)


class IndicTrans2Translator(_HFSeq2Seq):
    """IndicTrans2 English to Indic (distilled 200M by default).

    Licence: MIT. Access is gated on Hugging Face: accept the conditions on
    the model page once, then ``huggingface-cli login`` (or set ``HF_TOKEN``).
    """

    backend = "indictrans2"

    def __init__(self, model_name: str = DEFAULT_MODELS["indictrans2"], **kwargs: Any):
        kwargs.setdefault("trust_remote_code", True)
        super().__init__(model_name, **kwargs)
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.processor = _load_indic_processor()

    def _run(self, sources: list[str], src_lang: str, tgt_lang: str, n: int) -> list[str]:
        src, tgt = FLORES_CODES[src_lang], FLORES_CODES[tgt_lang]
        batch = self.processor.preprocess_batch(sources, src_lang=src, tgt_lang=tgt)
        inputs = self.tokenizer(batch, truncation=True, padding="longest", return_tensors="pt",
                                return_attention_mask=True).to(self.device)
        out = self._generate(inputs, use_cache=True, min_length=0, **self._gen_kwargs(n))
        decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return [t.strip() for t in self.processor.postprocess_batch(decoded, lang=tgt)]


def make_translator(config: dict[str, Any] | None = None, backend: str | None = None,
                    model: str | None = None, device: str | None = None,
                    half: bool | None = None) -> _HFSeq2Seq:
    """Build the translator named in ``[translation]`` of the config."""
    tcfg = (config or {}).get("translation", {})
    backend = backend or tcfg.get("backend", "nllb")
    if backend not in DEFAULT_MODELS:
        raise ValueError(f"unknown translation backend {backend!r}; use one of {sorted(DEFAULT_MODELS)}")
    # The config's model belongs to the config's backend; a different backend gets its default.
    if model is None:
        model = tcfg.get("model") if tcfg.get("backend", "nllb") == backend else None
    kwargs = dict(
        device=device,
        temperature=tcfg.get("sampling_temperature", 0.8),
        top_p=tcfg.get("top_p", 1.0),
        num_beams=tcfg.get("num_beams", 4),
        max_new_tokens=tcfg.get("max_new_tokens", 256),
        seed=tcfg.get("seed", 1234),
        half=half,
    )
    cls = NLLBTranslator if backend == "nllb" else IndicTrans2Translator
    return cls(model or DEFAULT_MODELS[backend], **kwargs)
