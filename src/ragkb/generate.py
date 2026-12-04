"""Grounded answer generation: the model proposes, the system verifies.

Why this is not a plain "write an answer with citations" prompt
---------------------------------------------------------------
It started as one. Measured on Qwen2.5-1.5B-Instruct, that design failed: the
model wrote fluent, largely correct prose and emitted **no** ``[S#]`` citations
at all, sometimes copying the RFC's own reference markers (``[URI]``,
``[RFC9110]``) instead. Moving the format into the system prompt did not fix it;
nor did three-shot demonstrations supplied as real chat turns. A 1.5B model will
not reliably honour a prose formatting convention.

Two changes fixed it:

1. **A structured contract.** The model emits a JSON object of discrete claims,
   each carrying its own source labels. Small instruct models follow a JSON
   schema far more reliably than a prose convention: this moved citation
   emission from 0% to effectively every claim.
2. **Verification, not trust.** Every proposed claim is checked against the text
   of the source it cites before it is allowed into the answer. A claim citing an
   unknown label, or whose content does not overlap its cited source, is removed
   from the answer and reported. If no claim survives, the system abstains.

The second point is the important one. The guarantee the system offers is not
"the model was told to be grounded" but "no sentence reaches the user unless it
cited a real retrieved source and its content overlapped that source". The
overlap test is lexical and therefore imperfect — it cannot catch a sentence that
contradicts its source while reusing its vocabulary — and GROUNDING_EVALUATION.md
reports that limitation together with a manual review.

Decoding is greedy (temperature 0) so the evaluation is reproducible.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import re
import threading
import time
from typing import Sequence

from .config import GenerationConfig, resolve_device
from .grounding import support_ratio, unsupported_distinctive_tokens
from .prompts import ABSTAIN, build_messages

log = logging.getLogger(__name__)

_LABEL_RE = re.compile(r"^S(\d+)$")
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)
MAX_CLAIMS = 12          # the prompt asks for at most six; this is a hard cap


@dataclasses.dataclass
class Claim:
    text: str
    labels: list[str]
    support: float | None
    supported: bool
    reason: str = ""
    repaired_from: list[str] | None = None   # original labels, if re-attributed


@dataclasses.dataclass
class GeneratedAnswer:
    question: str
    answer: str
    abstained: bool
    citations: list[str]
    sources: list[dict]
    cited_sources: list[dict]
    invalid_citations: list[str]
    uncited_sentences: list[str]
    dropped_claims: list[dict]
    repaired_claims: list[dict]
    injection_signals: list[dict]
    parse_failed: bool
    generation_ms: float
    prompt_tokens: int
    completion_tokens: int
    model: str
    raw_output: str = ""

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["generation_ms"] = round(self.generation_ms, 3)
        return d


def _extract_json(raw: str) -> dict | None:
    """Parse the model's JSON, tolerating code fences and trailing prose."""
    text = _JSON_FENCE_RE.sub("", (raw or "").strip()).strip()
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1] if "{" in text else ""):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class AnswerGenerator:
    _lock = threading.Lock()

    def __init__(self, cfg: GenerationConfig, support_threshold: float = 0.5,
                 idf: dict[str, float] | None = None,
                 distinctive_idf_threshold: float = 4.0):
        self.cfg = cfg
        self.support_threshold = support_threshold
        # IDF table from the BM25 index, used to decide which words in a claim
        # are distinctive enough that their absence from the evidence is fatal.
        self.idf = idf
        self.distinctive_idf_threshold = distinctive_idf_threshold
        self.device = resolve_device(cfg.device)
        self._model = None
        self._tok = None

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> "AnswerGenerator":
        if self._model is not None:
            return self
        with self._lock:
            if self._model is not None:
                return self
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.cfg.model_name)
            dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
            m = AutoModelForCausalLM.from_pretrained(self.cfg.model_name, dtype=dtype)
            m.eval().to(self.device)
            self._model = m
            log.info("loaded generator %s on %s (%s)", self.cfg.model_name,
                     self.device, dtype)
        return self

    def warmup(self) -> "AnswerGenerator":
        self.load()
        self._complete([{"role": "user", "content": "Reply with OK."}], max_new_tokens=4)
        return self

    # -- raw completion ----------------------------------------------------
    def _complete(self, messages: list[dict], max_new_tokens: int | None = None
                  ) -> tuple[str, int, int]:
        self.load()
        import torch
        text = self._tok.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
        enc = self._tok(text, return_tensors="pt", truncation=True,
                        max_length=self.cfg.max_context_tokens + 1536)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        prompt_tokens = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            out = self._model.generate(
                **enc,
                max_new_tokens=max_new_tokens or self.cfg.max_new_tokens,
                do_sample=self.cfg.temperature > 0,
                temperature=self.cfg.temperature if self.cfg.temperature > 0 else None,
                pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id,
            )
        new = out[0][prompt_tokens:]
        return (self._tok.decode(new, skip_special_tokens=True).strip(),
                prompt_tokens, int(new.shape[0]))

    # -- verification ------------------------------------------------------
    def _check(self, text: str, labels: list[str],
               source_texts: dict[str, str]) -> tuple[bool, float, set[str]]:
        """Score one claim against one set of source labels.

        A claim is supported only if it both overlaps its evidence *and*
        introduces no rare term the evidence never mentions. The second
        condition is what the overlap ratio alone cannot express: a sentence
        about SameSite shares "attribute", "cookie" and "sent" with any cookie
        passage and scores highly, while the single word carrying the claim
        appears nowhere in the evidence.
        """
        body = " ".join(source_texts.get(l, "") for l in labels)
        ratio = support_ratio(text, body)
        missing = unsupported_distinctive_tokens(
            text, body, self.idf, self.distinctive_idf_threshold)
        supported = (ratio == ratio                       # not NaN
                     and ratio >= self.support_threshold
                     and not missing)
        return supported, ratio, missing

    @staticmethod
    def _parse_claim(item) -> tuple[str, list[str]] | None:
        """Normalise one entry of the model's ``claims`` array."""
        if isinstance(item, str):
            item = {"text": item, "sources": []}
        if not isinstance(item, dict):
            return None
        text = str(item.get("text", "")).strip()
        if not text:
            return None
        raw = item.get("sources") or item.get("source") or []
        if isinstance(raw, str):
            raw = [raw]
        return text, [str(l).strip().strip("[]") for l in raw]

    def _verify_claims(self, payload: dict, mapping: list[dict],
                       source_texts: dict[str, str]) -> tuple[list[Claim], list[Claim]]:
        """Check every proposed claim against the source it cites.

        A claim whose cited source does not support it is not discarded
        immediately: the same text is scored against every other retrieved
        source, and if one of them supports it the citation is *repaired* rather
        than the claim lost. This matters in practice -- the most common
        generator error observed was mis-attribution, lifting wording from the
        correct passage while labelling it with a neighbouring one, and
        abstaining there throws away a correct answer for which correct evidence
        was genuinely retrieved.

        Repair never weakens the guarantee: the claim still has to pass the same
        two checks against a source that was actually retrieved and shown to the
        model, and every repair is recorded so the rate can be reported.
        """
        valid = {m["label"] for m in mapping}
        kept: list[Claim] = []
        dropped: list[Claim] = []
        raw_claims = payload.get("claims") or []
        if not isinstance(raw_claims, list):
            return [], []

        for item in raw_claims[:MAX_CLAIMS]:
            parsed = self._parse_claim(item)
            if parsed is None:
                continue
            text, labels = parsed
            cited = [l for l in labels if _LABEL_RE.match(l) and l in valid]
            unknown = [l for l in labels if l not in valid]

            # 1. Score against the labels the model chose.
            supported, ratio, missing = (self._check(text, cited, source_texts)
                                         if cited else (False, float("nan"), set()))
            final_labels, repaired_from = cited, None

            # 2. If that failed, look for a source that does support the claim.
            if not supported:
                alternatives = []
                for label in sorted(valid):
                    ok, alt_ratio, _ = self._check(text, [label], source_texts)
                    if ok:
                        alternatives.append((alt_ratio, label))
                if alternatives:
                    ratio, best_label = max(alternatives)
                    final_labels = [best_label]
                    repaired_from = cited or labels
                    supported, missing = True, set()

            if supported:
                kept.append(Claim(text, final_labels, round(ratio, 4), True,
                                  repaired_from=repaired_from))
                continue

            if not cited:
                reason = (f"cites unknown label(s) {unknown}" if unknown
                          else "cites no valid source label")
            elif missing:
                reason = ("asserts term(s) absent from every retrieved source: "
                          + ", ".join(sorted(missing)))
            else:
                reason = (f"content overlap {ratio:.2f} with every retrieved source "
                          f"is below the threshold of {self.support_threshold}")
            dropped.append(Claim(text, labels,
                                 None if ratio != ratio else round(ratio, 4),
                                 False, reason=reason))
        return kept, dropped

    @staticmethod
    def _compose(claims: Sequence[Claim]) -> str:
        parts = []
        for c in claims:
            text = c.text.rstrip()
            if text.endswith("."):
                text = text[:-1]
            parts.append(f"{text} {''.join(f'[{l}]' for l in c.labels)}.")
        return " ".join(parts)

    # -- main entry point --------------------------------------------------
    def answer(self, question: str, hits: Sequence) -> GeneratedAnswer:
        messages, mapping = build_messages(question, hits)
        source_texts = {m["label"]: h.text for m, h in zip(mapping, hits)}
        signals = [{"label": m["label"], "citation": m["citation"],
                    "signals": m["injection_signals"]}
                   for m in mapping if m["injection_signals"]]

        t0 = time.perf_counter()
        if not hits:
            return GeneratedAnswer(
                question=question,
                answer=f"{ABSTAIN} No relevant passages were retrieved from the "
                       f"knowledge base for this question.",
                abstained=True, citations=[], sources=[], cited_sources=[],
                invalid_citations=[], uncited_sentences=[], dropped_claims=[], repaired_claims=[],
                injection_signals=[], parse_failed=False,
                generation_ms=(time.perf_counter() - t0) * 1000,
                prompt_tokens=0, completion_tokens=0, model=self.cfg.model_name)

        raw, ptok, ctok = self._complete(messages)
        elapsed = (time.perf_counter() - t0) * 1000
        payload = _extract_json(raw)

        if payload is None:
            log.warning("generator returned unparseable output; abstaining")
            return GeneratedAnswer(
                question=question,
                answer=f"{ABSTAIN} The answer could not be produced in a verifiable "
                       f"form, so no claim is reported.",
                abstained=True, citations=[], sources=mapping, cited_sources=[],
                invalid_citations=[], uncited_sentences=[], dropped_claims=[], repaired_claims=[],
                injection_signals=signals, parse_failed=True,
                generation_ms=elapsed, prompt_tokens=ptok, completion_tokens=ctok,
                model=self.cfg.model_name, raw_output=raw)

        kept, dropped = self._verify_claims(payload, mapping, source_texts)
        model_says_sufficient = bool(payload.get("sufficient", bool(kept)))
        missing = str(payload.get("missing", "")).strip()

        if not kept or not model_says_sufficient:
            reason = missing or (
                "no proposed claim could be verified against a retrieved source"
                if dropped else "the retrieved sources do not answer this question")
            return GeneratedAnswer(
                question=question, answer=f"{ABSTAIN} {reason}",
                abstained=True, citations=[], sources=mapping, cited_sources=[],
                invalid_citations=sorted({l for c in dropped for l in c.labels
                                          if l not in source_texts}),
                uncited_sentences=[c.text for c in dropped if not c.labels],
                dropped_claims=[dataclasses.asdict(c) for c in dropped], repaired_claims=[],
                injection_signals=signals, parse_failed=False,
                generation_ms=elapsed, prompt_tokens=ptok, completion_tokens=ctok,
                model=self.cfg.model_name, raw_output=raw)

        used: list[str] = []
        for c in kept:
            for l in c.labels:
                if l not in used:
                    used.append(l)
        answer_text = self._compose(kept)
        repaired = [c for c in kept if c.repaired_from]
        if dropped:
            log.info("dropped %d unverified claim(s)", len(dropped))
        if repaired:
            log.info("repaired citation on %d claim(s)", len(repaired))

        return GeneratedAnswer(
            question=question, answer=answer_text, abstained=False, citations=used,
            sources=mapping,
            cited_sources=[m for m in mapping if m["label"] in used],
            repaired_claims=[dataclasses.asdict(c) for c in repaired],
            invalid_citations=sorted({l for c in dropped for l in c.labels
                                      if l not in source_texts}),
            uncited_sentences=[c.text for c in dropped if not c.labels],
            dropped_claims=[dataclasses.asdict(c) for c in dropped],
            injection_signals=signals, parse_failed=False,
            generation_ms=elapsed, prompt_tokens=ptok, completion_tokens=ctok,
            model=self.cfg.model_name, raw_output=raw)

    def describe(self) -> dict:
        return {"model": self.cfg.model_name, "device": self.device,
                "temperature": self.cfg.temperature,
                "max_new_tokens": self.cfg.max_new_tokens,
                "context_chunks": self.cfg.context_chunks,
                "support_threshold": self.support_threshold,
                "contract": "structured-json-claims-with-verification"}
