"""Czech → English for the transcript.

- local: opus-mt-cs-en (Marian, ONNX int8, Helsinki-NLP via Xenova) on the CPU, ~0.5-1 s a sentence, works offline.
- glm:   GLM 5.3 Flash on AurumLLM, better with technical terms; used when reachable (setting "translator":
         "auto" = GLM when reachable else local, "local", or "glm").
Parakeet v3 doesn't report the language, so a line counts as Czech when its words look Czech."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np

from . import config

MODEL_DIR = config.PROJECT / "models" / "opus-mt-cs-en"

CZ_DIACRITICS = set("ěščřžýůťďňĚŠČŘŽÝŮŤĎŇ")          # letters English never uses
CZ_VOWEL_ACCENTS = set("áíéúóÁÍÉÚÓ")                  # also in other languages: count them less
CZ_WORDS = frozenset("""je se že jsem jsme jsi jste jsou není nejsou být byl byla bylo byli bych bychom jako ale
takže tady tam jo ano už ještě také taky mám máme máš asi prostě vlastně teda tedy nebo protože tohle toto tento tato
tyto mít můžeme musíme něco nějak proto potom pak jenom jen dobře dobrý děkuji děkuju který která které kteří když
jak co kde kdy proč ten ta to ty tak pro na do od za při podle mezi před pod nad bez s z k v u o i a""".split())
EN_WORDS = frozenset("""the and is are was were be been this that these those with from have has had not you we they
it's i'm don't can will would should could there their what which who when where why how so but if or of in on at
to for by as an a""".split())


def detect_lang(text: str) -> str:
    """'cs' or 'en' for one transcript line."""
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text)   # keep "it's" whole
    if not words:
        return "en"
    low = [w.lower() for w in words]
    strong = sum(1 for w in words if any(c in CZ_DIACRITICS for c in w))
    weak = sum(1 for w in words if any(c in CZ_VOWEL_ACCENTS for c in w))
    cz = sum(1 for w in low if len(w) > 1 and w in CZ_WORDS)   # one-letter words (a, s, v, i…) are too ambiguous
    en = sum(1 for w in low if w in EN_WORDS)
    score = (2 * strong + weak + cz - en) / len(words)
    return "cs" if score >= 0.25 or (strong and strong >= len(words) * 0.15) else "en"


class LocalTranslator:
    """Greedy decoding of the Marian model with onnxruntime (no KV cache: lines are short)."""
    EOS, PAD = 0, 62508

    def __init__(self, threads: int = 2):
        self.threads = threads
        self._lock = threading.Lock()
        self.ready = False
        self.error = ""

    @staticmethod
    def available() -> bool:
        return (MODEL_DIR / "onnx" / "encoder_model_quantized.onnx").exists()

    def load(self) -> None:
        if self.ready:
            return
        import onnxruntime as ort
        import sentencepiece as spm
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        p = ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(str(MODEL_DIR / "onnx" / "encoder_model_quantized.onnx"), so, providers=p)
        self.dec = ort.InferenceSession(str(MODEL_DIR / "onnx" / "decoder_model_quantized.onnx"), so, providers=p)
        self.vocab = json.loads((MODEL_DIR / "vocab.json").read_text())
        self.inv = {v: k for k, v in self.vocab.items()}
        self.src = spm.SentencePieceProcessor(model_file=str(MODEL_DIR / "source.spm"))
        self.tgt = spm.SentencePieceProcessor(model_file=str(MODEL_DIR / "target.spm"))
        self.unk = self.vocab.get("<unk>", 1)
        self.ready = True

    def _one(self, text: str, max_new: int = 160) -> str:
        ids = [self.vocab.get(p, self.unk) for p in self.src.encode(text, out_type=str)][:400] + [self.EOS]
        x = np.array([ids], dtype=np.int64)
        m = np.ones_like(x)
        h = self.enc.run(None, {"input_ids": x, "attention_mask": m})[0]
        out = [self.PAD]
        for _ in range(max_new):
            logits = self.dec.run(None, {"input_ids": np.array([out], dtype=np.int64), "encoder_hidden_states": h,
                                         "encoder_attention_mask": m})[0][0, -1]
            logits[self.PAD] = -1e9
            t = int(logits.argmax())
            if t == self.EOS:
                break
            out.append(t)
            if len(out) > 8 and len(set(out[-6:])) == 1:   # stuck repeating one token
                break
        return self.tgt.decode_pieces([self.inv.get(i, "") for i in out[1:]])

    def translate(self, text: str) -> str:
        self.load()
        parts = [p for p in re.split(r"(?<=[.!?…])\s+", text.strip()) if p.strip()] or [text]
        with self._lock:
            return " ".join(self._one(p) for p in parts).strip()


GLM_PROMPT = """Translate these Czech lines from a live machine transcript of a scientific talk or meeting into
natural English. The transcript has recognition errors: translate what was meant, keep technical terms (chemistry,
molecular dynamics, force fields, NMR, membranes) precise, keep numbers and units, don't add anything. Lines that are
already English: return them unchanged. Answer with one JSON object mapping each id to its English text."""


async def glm_translate(llm, lines: list, context: list) -> dict:
    """lines: [{"id", "text"}]; context: earlier English lines for consistency. Returns {id: english}."""
    from .llm import parse_json
    user = (GLM_PROMPT + "\n\nEarlier lines (English, for context):\n" + ("\n".join(context[-4:]) or "(none)")
            + "\n\nLines to translate:\n" + json.dumps({x["id"]: x["text"] for x in lines}, ensure_ascii=False))
    out = parse_json(await llm.chat([{"role": "user", "content": user}], model=config.MODEL_FAST, effort="low",
                                    max_tokens=4000, think=600, timeout=120))
    return {k: str(v).strip() for k, v in out.items() if isinstance(v, (str, int, float)) and str(v).strip()}


_LOCAL: LocalTranslator | None = None


def local() -> LocalTranslator:
    global _LOCAL
    if _LOCAL is None:
        _LOCAL = LocalTranslator()
    return _LOCAL


def translate_turns_file(path: Path) -> int:
    """For the speaker pass: add English to the Czech turns of speakers/clean.json-style rows ({"x": text}).
    Returns how many were translated."""
    rows = json.loads(path.read_text())
    n = 0
    tr = local()
    for r in rows:
        if detect_lang(r.get("x", "")) == "cs" and "\n→ " not in r.get("x", ""):
            r["x"] = f"{r['x']}\n→ {tr.translate(r['x'])}"
            n += 1
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    tmp.replace(path)
    return n
