"""The dictionary of domain terms (Lexicon) and the smart correction pass over the live transcript (TermFixer).

Parakeet doesn't know a research group's vocabulary. Acronyms, names and rare technical words come out as ordinary
words that sound alike (heard on this laptop: "egg" for ECC, "Pop's" for POPS, "charm 36" for CHARMM36, "Carplus"
for Karplus, "Hasu-Lelton" for Haasnoot-Altona). The Lexicon collects such terms from the local context (the papers
index, earlier meetings, the prep brief and files, the user's own words) and matches every new line against them by
sound, in about a millisecond: each term gets spoken forms ("charm thirty six", "pop see", "ee see see") and two
phonetic keys (a fine one for scoring, a coarse one for lookup through a deletion index). Words Parakeet was unsure
about (low token log-probability) widen the search. Only lines with a plausible match go to the fast model
(TermFixer), which decides whether the term was really meant; most lines need no model call.

The user's offline pipeline (unsure spans -> glossary -> a smart model -> corrections) rebuilt for live use.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

VERSION = 4                      # of the extractor: part of the cache fingerprint
SOURCES = ("custom", "brief", "files", "meetings", "papers")   # priority order when a term comes from several
CALL_AT = 0.72                   # a candidate scoring this much sends the line to the model
UNSURE_LOGP = -0.5               # a word whose weakest token is below this is "unsure": wider search, more evidence
MAX_TERMS = 5000

# ---------------------------------------------------------------------------------------------- common English
_HUNSPELL = [Path("/usr/share/hunspell/en_US.dic"), Path("/usr/share/hunspell/en_GB.dic"),
             Path("/usr/share/myspell/en_US.dic")]
_COMMON: set | None = None       # lowercase words of a general English dictionary (the recogniser knows them)
_PROPER: set | None = None       # capitalised entries of that dictionary (famous names, places), lowercased
_CLOCK = threading.Lock()

STOP = frozenset("""a an the and or but if of to in on at by for with from as is are was were be been being it its this
that these those there here we you he she they i me my our your his her their them us do does did done have has had not
no so than then too very can could would should will shall may might must just also about into over under up down out
off again only own same such what which who whom whose when where why how all any both each few more most other some
nor once yeah okay ok uh um mm like right well oh hmm im ive id ill youre youve youll hes shes theyre weve wed
dont doesnt didnt cant couldnt wont wouldnt shouldnt isnt arent wasnt werent hasnt havent thats theres whats lets
gonna wanna kinda sorta""".split())

_ROLES = frozenset("me speaker supervisor postdoc student host moderator chair audience unknown speech you someone "
                   "person colleague researcher".split())

_UNITS = frozenset("""kj kcal mol mm nm um pm fs ps ns us ms mev ev mhz ghz khz hz mv kv mw kda da ppm ppb kb mb gb
tb nn pn wt vol rpm""".split())


def _hunspell_words(dic: Path) -> list:
    """Every word form of a hunspell dictionary: its stems expanded with the affix rules (remove = re + move)."""
    aff = dic.with_suffix(".aff")
    enc = "utf-8"
    try:
        head = aff.read_bytes()[:4000].decode("latin-1")
        m = re.search(r"^SET\s+(\S+)", head, re.M)
        enc = m.group(1) if m else enc
        rules: dict = {}
        for line in aff.read_text(encoding=enc, errors="ignore").splitlines():
            p = line.split()
            if len(p) < 4 or p[0] not in ("PFX", "SFX"):
                continue
            if len(p) == 4 and p[2] in "YN" and p[3].isdigit():
                rules[p[1]] = (p[0], p[2] == "Y", [])
            elif p[1] in rules and len(p) >= 5:
                strip = "" if p[2] == "0" else p[2]
                add = "" if p[3] == "0" else p[3].split("/")[0]
                cond = re.compile(("^" + p[4]) if p[0] == "PFX" else (p[4] + "$")) if p[4] != "." else None
                rules[p[1]][2].append((strip, add, cond))
        lines = dic.read_text(encoding=enc, errors="ignore").splitlines()[1:]
    except (OSError, LookupError):
        return []
    out = []
    for line in lines:
        w, _, flags = line.strip().partition("/")
        if not w:
            continue
        out.append(w)
        sfx, pfx = [], []
        for f in flags:
            r = rules.get(f)
            if r is None:
                continue
            kind, cross, items = r
            for strip, add, cond in items:
                if cond is not None and not cond.search(w):
                    continue
                if kind == "SFX" and w.endswith(strip):
                    sfx.append((w[: len(w) - len(strip)] + add, cross))
                elif kind == "PFX" and w.startswith(strip):
                    pfx.append((add, len(strip), cross))
        out += [s for s, _ in sfx]
        for add, n, cross in pfx:
            out.append(add + w[n:])
            if cross:
                out += [add + s[n:] for s, c in sfx if c]
    return out


def _load_common(cache_dir: Path | None = None) -> None:
    global _COMMON, _PROPER
    with _CLOCK:
        if _COMMON is not None:
            return
        dics = [p for p in _HUNSPELL if p.exists()]
        sig = "|".join(f"{p}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in dics)
        cache = (cache_dir / "common-words.txt") if cache_dir else None
        words = None
        if cache is not None:
            try:
                lines = cache.read_text(encoding="utf-8").split("\n")
                if lines[0] == sig:
                    words = lines[1:]
            except OSError:
                pass
        if words is None:
            words = sorted({w for p in dics for w in _hunspell_words(p)})
            if cache is not None:
                try:
                    cache.write_text(sig + "\n" + "\n".join(words), encoding="utf-8")
                except OSError:
                    pass
        common, proper = set(), set()
        for w in words:
            if w and w.replace("'", "").isalpha():
                (common if w[0].islower() else proper).add(fold(w).lower())
        if not common:   # no dictionary on this machine: the stop words at least
            common = set(STOP)
        common |= STOP
        _COMMON, _PROPER = common, proper - common


@lru_cache(maxsize=100000)
def is_common(w: str) -> bool:
    """w: a folded lowercase word. True when a general English dictionary has it (also as a plural, -ed, -ing...)."""
    if _COMMON is None:
        _load_common()
    if w in _COMMON:
        return True
    for suf, rep in (("'s", ""), ("s", ""), ("es", ""), ("ies", "y"), ("ed", ""), ("ed", "e"), ("d", ""),
                     ("ing", ""), ("ing", "e"), ("ly", ""), ("er", ""), ("ers", ""), ("est", ""), ("al", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            stem = w[: len(w) - len(suf)] + rep
            if stem in _COMMON:
                return True
            if suf in ("ed", "ing", "er", "est") and len(stem) > 3 and stem[-1] == stem[-2] and stem[:-1] in _COMMON:
                return True
    return False


def is_proper(w: str) -> bool:
    if _PROPER is None:
        _load_common()
    return w in _PROPER


# ---------------------------------------------------------------------------------------------- text helpers
_SPECIAL = str.maketrans({"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "ß": "ss", "æ": "ae", "Æ": "AE", "đ": "d",
                          "Đ": "D", "ı": "i", "œ": "oe", "’": "'", "‘": "'", "−": "-", "–": "-", "‐": "-"})


def fold(s: str) -> str:
    """ASCII letters for keys: Slavíček -> Slavicek, Hückel -> Huckel."""
    if s.isascii():
        return s
    s = unicodedata.normalize("NFKD", s.translate(_SPECIAL))
    return "".join(c for c in s if not unicodedata.combining(c))


def norm_term(s: str) -> str:
    """A term folded, lowercase, single spaces."""
    return re.sub(r"\s+", " ", fold(s).lower()).strip()


def surface_key(s: str) -> str:
    """How a term is written, ignoring case and the kind of separator (Lennard Jones = Lennard-Jones), but not
    whether it is one word or two (electro meter is not electrometer)."""
    return re.sub(r"[\s\-/_]+", " ", norm_term(s)).strip()


def ident(s: str) -> str:
    """The identity of a term: spelling variants are one term (TIP4P/2005 = TIP4P-2005, Lennard Jones)."""
    return re.sub(r"[\s\-/_.]+", "", norm_term(s))


_WORD = re.compile(r"[^\W_]+(?:['’][^\W\d_]+)?")         # words with their original characters (positions kept)
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(digits: str) -> str:
    """How a number is said: 36 -> thirty six, 2019 -> twenty nineteen, 0.75's parts are separate tokens."""
    if not digits.isdigit():
        return digits
    if len(digits) > 4 or (len(digits) > 1 and digits[0] == "0"):
        return " ".join(_ONES[int(c)] for c in digits)
    n = int(digits)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + num_words(str(n % 100)))
    if 1100 <= n < 2000 or 2010 <= n < 2100:
        lo = n % 100
        return num_words(str(n // 100)) + " " + (num_words(str(lo)) if lo >= 10 else
                                                  ("oh " + _ONES[lo]) if lo else "hundred")
    return _ONES[n // 1000] + " thousand" + ("" if n % 1000 == 0 else " " + num_words(str(n % 1000)))


# ---------------------------------------------------------------------------------------------- phonetic keys
# Letter names as fine keys (see _fine_word): how a spelled acronym sounds.
_LETTER = {"a": "e", "b": "bi", "c": "si", "d": "di", "e": "i", "f": "ef", "g": "ji", "h": "ex", "i": "ai",
           "j": "je", "k": "ke", "l": "el", "m": "em", "n": "en", "o": "o", "p": "pi", "q": "kiu", "r": "ar",
           "s": "es", "t": "ti", "u": "iu", "v": "vi", "w": "dabliu", "x": "eks", "y": "wai", "z": "si"}
_CONS_RULES = [(re.compile(a), b) for a, b in (
    (r"x", "ks"), (r"^kn", "n"), (r"^wr", "r"), (r"^ps(?=[aeiouy])", "s"), (r"sch", "sk"), (r"tch", "x"), (r"ch(?=[rl])", "k"),
    (r"^chem", "kem"), (r"ch", "x"), (r"sh", "x"), (r"ph", "f"), (r"th", "t"), (r"wh", "w"), (r"gh", "g"),
    (r"ck", "k"), (r"qu", "kw"), (r"q", "k"), (r"c(?=[eiy])", "s"), (r"c", "k"), (r"z", "s"),
    (r"dg", "j"), (r"ti(?=o)", "x"), (r"si(?=o)", "x"))]
_VRUN = {"a": "a", "aa": "a", "ai": "e", "ay": "e", "ae": "e", "au": "o", "e": "e", "ee": "i", "ea": "i", "ei": "e",
         "ey": "e", "eu": "u", "i": "i", "ie": "i", "ii": "i", "o": "o", "oo": "u", "ou": "u", "oa": "o", "oi": "o",
         "oy": "o", "oe": "o", "u": "u", "ue": "u", "ui": "u", "y": "i", "eye": "ai"}
_VOWEL_RUN = re.compile(r"[aeiouy]+")
VOWELS = frozenset("aeiou")


@lru_cache(maxsize=50000)
def _fine_word(w: str, silent_e: bool = True) -> str:
    """Fine phonetic key of one folded lowercase word: spelling folded to sounds, vowels to five classes."""
    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return ""
    if silent_e and len(w) > 3 and w[-1] == "e" and w[-2] not in "aeiouy" and _VOWEL_RUN.search(w[:-2]):
        w = w[:-1]                                   # silent final e: pope -> pop, phase -> phas
    for pat, rep in _CONS_RULES:
        w = pat.sub(rep, w)
    w = ("Y" + w[1:]) if w[:1] == "y" and len(w) > 1 and w[1] in "aeiou" else w   # initial y is a consonant
    w = _VOWEL_RUN.sub(lambda m: _VRUN.get(m.group(0), m.group(0)[0].replace("y", "i")), w).replace("Y", "y")
    w = re.sub(r"h(?![aeiou])", "", w)               # h only sounds before a vowel
    return w


def _squash(k: str) -> str:
    """Joined pieces: a doubled consonant is one sound (pop + pee); vowels stay (tee + ee is two syllables)."""
    return re.sub(r"([^aeiou])\1+", r"\1", k)


_COARSE = str.maketrans({"e": "a", "i": "a", "o": "a", "u": "a", "b": "p", "d": "t", "g": "k", "v": "f", "j": "x"})


def coarse(fine: str) -> str:
    """Coarse key for lookup: one vowel, voiced = unvoiced."""
    return re.sub(r"(.)\1+", r"\1", fine.translate(_COARSE))


@lru_cache(maxsize=50000)
def _piece_keys(tok: str, heard: bool) -> list:
    """Fine keys of one token, as it may be said. A token mixes letters and digits ("Charm36" -> charm + 36);
    single letters and acronyms are spelled out."""
    out = [""]
    for part in re.findall(r"[A-Za-z]+|\d+", fold(tok).replace("'", "")):
        if part.isdigit():
            opts = ["".join(_fine_word(x) for x in num_words(part).split())]
        elif len(part) == 1 and part not in ("a", "A", "I"):
            opts = [_LETTER[part.lower()]]
        elif heard and part.isupper() and len(part) <= 5:
            spelled = "".join(_LETTER[c] for c in part.lower())
            opts = [spelled] + ([_fine_word(part.lower())] if _VOWEL_RUN.search(part.lower()) and len(part) >= 3
                                else [])
        else:
            low = part.lower()
            opts = [_fine_word(low)]
            if heard and len(low) > 3 and low.endswith("e") and _fine_word(low, False) != opts[0]:
                opts.append(_fine_word(low, False))     # "Pope" may be POPE said "pop-ee"
        out = [a + b for a in out for b in opts][:4]
    return out


_ONSET = r"(?:str|spr|scr|spl|thr|chr|sch|bl|br|ch|cl|cr|dr|fl|fr|gl|gr|kl|kr|pl|pr|sc|sh|sk|sl|sm|sn|sp|st|sw|th|tr|" \
         r"tw|wh|wr|ph|[bcdfghjklmnpqrstvwxz])?"
_CODA = r"(?:rms|rks|nds|nts|nks|ncs|ck|ct|ft|ld|lf|lk|lm|lp|lt|mb|mp|nd|nk|ns|nt|ng|pt|rb|rc|rd|rk|rl|rm|rn|rp|rs|" \
        r"rt|sk|sp|st|th|ts|ps|ks|ms|ls|cs|[bcdfghjklmnpqrstvwxz])?"
_SYLLABLES = re.compile(f"(?:{_ONSET}[aeiouy]+{_CODA}){{1,3}}")


def _pronounceable(w: str) -> bool:
    """Can an acronym be read as a word (POPS, CHARMM, GROMACS, AMBER) rather than spelled (ECC, DPPC, POPC)?"""
    w = re.sub(r"(.)\1+", r"\1", w.lower())
    return len(w) >= 3 and bool(_SYLLABLES.fullmatch(w))


@lru_cache(maxsize=20000)
def spoken_forms(term: str) -> list:
    """Fine keys of the ways a term is said: CHARMM36 -> "charm thirty six"; POPC -> "pop see" or "pee oh pee see";
    ECC -> "ee see see"; Haasnoot-Altona -> "haasnoot altona"."""
    parts = []
    for chunk in re.findall(r"[A-Za-z]+|\d+", fold(term).replace("'", "")):
        if chunk.isdigit():
            parts.append(["".join(_fine_word(x) for x in num_words(chunk).split())])
            continue
        # camel case: ProsECCo -> Pros ECC o, OpenMM -> Open MM, pKa -> p Ka
        for sub in re.findall(r"[A-Z]+(?=[A-Z][a-z]{2,})|[A-Z]?[a-z]+|[A-Z]+", chunk) or [chunk]:
            low = sub.lower()
            if len(sub) == 1:
                parts.append([_LETTER[low]] if sub not in ("a",) else [_fine_word(low)])
            elif sub.isupper():
                opts = []
                spelled = "".join(_LETTER[c] for c in low)
                if len(sub) <= 6 or not _pronounceable(sub):
                    opts.append(spelled)
                if _pronounceable(sub):
                    opts.append(_fine_word(low, False))   # POPE as a word is "pope-ee", not "pope"
                if len(sub) >= 4 and sub[0] not in "AEIOU" and _pronounceable(sub[:-1]) and not _pronounceable(sub):
                    # POPC: pop + see
                    opts.append(_fine_word(low[:-1]) + _LETTER[low[-1]])
                if len(sub) >= 4 and sub[-1] == "S" and _pronounceable(sub[:-1]):            # POPS: pops
                    opts.append(_fine_word(low))
                parts.append(list(dict.fromkeys(opts)))
            else:
                parts.append([_fine_word(low)])
    keys = [""]
    for opts in parts:
        keys = [a + b for a in keys for b in opts][:6]
    extra = []
    for chunk in re.findall(r"[A-Za-z]+\d*", fold(term)):
        letters = re.sub(r"\d", "", chunk)
        digits = chunk[len(letters):]
        tail = "".join(_fine_word(x) for x in num_words(digits).split()) if digits else ""
        if re.search(r"[a-z][A-Z]|[A-Z]{2}[a-z]", letters) and len(letters) >= 5 and _pronounceable(letters):
            extra.append(_fine_word(letters.lower(), False) + tail)       # prosECCo75: "prosecco seventy five"
        if letters.isupper() and len(letters) >= 5:
            for cut in range(1, len(letters) - 2):                        # NBFIX: "N B fix"
                head, word = letters[:cut], letters[cut:].lower()
                if is_common(word) and len(word) >= 3:
                    extra.append("".join(_LETTER[c] for c in head.lower()) + _fine_word(word) + tail)
    if len(re.findall(r"[A-Za-z]+\d*", fold(term))) == 1 and not re.search(r"[\s\-/]", term):
        keys = keys + extra                                               # one-piece terms only
    return list(dict.fromkeys(_squash(k) for k in keys if k))


def _wdist(a: str, b: str) -> float:
    """Weighted edit distance of two fine keys: vowels and similar consonants are cheap to swap."""
    return _wdist_c(a, b) if len(a) <= len(b) else _wdist_c(b, a)


_SIMILAR = {frozenset(p) for p in ("bp", "dt", "gk", "fv", "sx", "mn", "jx", "lr", "kx", "sj", "wv")}


@lru_cache(maxsize=200000)
def _wdist_c(a: str, b: str) -> float:
    def sub(x, y):
        if x == y:
            return 0.0
        if x in VOWELS and y in VOWELS:
            return 0.4
        return 0.5 if frozenset((x, y)) in _SIMILAR else 1.0

    def indel(x):
        return 0.5 if x in VOWELS else 0.6 if x in "hwyr" else 1.0     # r: dropped after vowels (Laurdan, Lodan)
    prev = [0.0]
    for y in b:
        prev.append(prev[-1] + indel(y))
    for x in a:
        cur = [prev[0] + indel(x)]
        for j, y in enumerate(b):
            cur.append(min(prev[j] + sub(x, y), prev[j + 1] + indel(x), cur[j] + indel(y)))
        prev = cur
    return prev[-1]


def similarity(heard_key: str, term_key: str) -> float:
    n = max(len(heard_key), len(term_key))
    return 1.0 - _wdist(heard_key, term_key) / n if n else 0.0


# Letter names that rhyme and are easily confused when an acronym is spelled out (T C C for E C C, N P for N B).
_LCLASS = {c: k for k, cs in {"E": "bcdegptvz", "A": "ahjk", "S": "fsx", "M": "mn", "I": "iy", "U": "quw"}.items()
           for c in cs}


def _lpattern(letters: str) -> str:
    return "".join(_LCLASS.get(c, c) for c in letters.lower())


def spelled_similarity(a: str, b: str) -> float:
    """Two spelled acronyms of the same length: 1 - mismatches, where rhyming letters count 0.3."""
    a, b = a.lower(), b.lower()
    if len(a) != len(b) or not a:
        return 0.0
    cost = sum(0.0 if x == y else 0.3 if _LCLASS.get(x, x) == _LCLASS.get(y, y) else 1.0 for x, y in zip(a, b))
    return 1.0 - cost / len(a)


def _deletes(k: str, d: int) -> set:
    out, frontier = {k}, {k}
    for _ in range(d):
        frontier = {x[:i] + x[i + 1:] for x in frontier for i in range(len(x))}
        out |= frontier
    return out


def _depth(n: int) -> int:
    return 0 if n < 4 else 1 if n < 8 else 2


# ---------------------------------------------------------------------------------------------- term extraction
_ELEMENTS = frozenset("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br
Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os
Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm D""".split())
_TOKEN = re.compile(r"[A-Za-zÀ-ɏ0-9]+(?:[\-/+][A-Za-zÀ-ɏ0-9]+)*")
_NAME = re.compile(r"[A-ZÀ-ÞČŠŽŘĎŤŇ][a-zà-ɏ]+(?:-[A-ZÀ-ÞČŠŽŘĎŤŇ][a-zà-ɏ]+)*$")


def _is_formula(t: str) -> bool:
    m = re.fullmatch(r"((?:[A-Z][a-z]?\d*)+)[+\-]?\d?[+\-]?", t)
    if not m:
        return False
    groups = re.findall(r"([A-Z][a-z]?)(\d*)", m.group(1))
    if not all(g in _ELEMENTS for g, _ in groups):
        return False
    return any(n for _, n in groups) or any(len(g) == 2 for g, _ in groups)


_JUNK = frozenset("""gmbh phd et al eq eqs fig figs ref refs dr prof inc ltd co vs ie eg cf ca approx resp max min
std ref suppl www http https html org doi pdf tab tabs sec comput acc chem phys biophys lett rev res soc commun sci natl
proc biochem biol mol struct theor appl eur int opin curr jpcb jpca jacs jctc pccp acs nat""".split())


@lru_cache(maxsize=400000)
def classify(tok: str) -> str | None:
    """What kind of term a token from a text is: "acro" (ECC, POPC), "mixed" (CHARMM36, pKa, prosECCo75), "name"
    (Karplus, Haasnoot-Altona), "rare" (a lowercase word a general dictionary lacks: zwitterionic) or None."""
    t = tok.strip("-/+")
    if len(t) < 2:
        return None
    if t.islower() and t.isascii() and t.isalpha() and (len(t) < 6 or is_common(t)):
        return None                                  # the usual case: an ordinary word
    if t[0].isdigit() or re.fullmatch(r"[A-Z]\d{1,3}[a-z]?", t) or re.fullmatch(r"[IVXLC]+", t):
        return None                                  # 13C, 4C1, S1, R9, roman numerals
    letters = re.sub(r"[^A-Za-zÀ-ɏ]", "", t)
    low = fold(letters).lower()
    if len(letters) < 2 or low in _JUNK or low in _UNITS or _is_formula(t):
        return None
    digits = sum(c.isdigit() for c in t)
    upper = sum(c.isupper() for c in letters)
    if "-" in t and _NAME.match(t):                  # Lennard-Jones, Haasnoot-Altona (not Coarse-Grained)
        return "name" if any(not is_common(fold(p).lower()) for p in t.split("-")) else None
    if upper >= 2 and letters.isupper():
        if not digits and is_proper(low) or (len(letters) == 2 and is_common(low)):
            return None                              # DNA, USA: the recogniser knows them; OK
        if not digits and is_common(low):
            return "acro?"                           # POPS, but also INTRODUCTION: decided by how often
        return "acro"
    if upper >= 2 or digits or (upper == 1 and not t[0].isupper()):
        if len(t) < 3 or digits > len(letters):
            return None
        if upper == 0 and (is_common(low) or low in _UNITS):
            return None                              # log2, mol1, cm2
        if re.fullmatch(r"[a-z]{1,2}[A-Z][a-z]+", t) and is_common(t[re.search("[A-Z]", t).start():].lower()):
            return None                              # aThe: a footnote mark glued to a word
        return "mixed"
    if _NAME.match(t):
        parts = [fold(p).lower() for p in t.split("-")]
        if len(t) < 3 or (len(parts) == 1 and (is_common(parts[0]) or is_proper(parts[0]))):
            return None                              # Gibbs, Prague: the recogniser knows them
        return "name"
    if t.islower() and len(t) >= 6 and "-" not in t and not is_common(fold(t)):
        return "rare"
    return None


_DASHES = str.maketrans({"–": "-", "‐": "-", "‑": "-", "−": "-", "—": " "})


def _initial(text: str, start: int) -> bool:
    """Is the token at start the first of a sentence (a capital that says nothing)?"""
    before = text[max(0, start - 3):start].rstrip()
    return not before or before[-1] in ".!?:■•;\"" or before[-1].isdigit()


_DEF = re.compile(r"\(([A-Z][A-Za-z0-9\-]*[A-Z0-9][A-Za-z0-9]*s?)\)")


def _expansion(words: str, acro: str) -> str | None:
    """'... the electronic continuum correction' + 'ECC' -> 'electronic continuum correction'."""
    letters = [c.lower() for c in acro if c.isalpha() and c.isupper()]
    ws = words.split()
    for n in range(min(len(ws), len(letters) + 2), 0, -1):
        cand = ws[-n:]
        initials = "".join(re.sub(r"[^A-Za-z]", "", w)[:1].lower() for w in cand)
        parts = "".join(p[:1].lower() for w in cand for p in w.split("-") if p)
        if initials == "".join(letters) or parts == "".join(letters):
            if cand[0].lower() in STOP:
                continue
            return " ".join(cand)
    return None


class _Scan:
    """Counts candidate terms over many documents: occurrences, papers, chunks, acronym definitions, co-words."""

    def __init__(self):
        self.count, self.forms = Counter(), defaultdict(Counter)
        self.docs, self.chunks = defaultdict(set), defaultdict(list)
        self.kind = {}
        self.means = defaultdict(Counter)
        self.words: list = []        # per chunk: its content words (for related words)
        self.chunk_doc: list = []
        self.per_doc = Counter()     # (term, doc) -> chunks kept
        self.df = Counter()
        self.pairs = Counter()       # (word, next word), both lowercase: are joined "terms" usually written apart?

    def add(self, text: str, doc: str, skip_names: bool = False) -> None:
        text = text.translate(_DASHES)
        ci = len(self.words)
        content = {_stem(fold(w).lower()) for w in re.findall(r"[A-Za-zÀ-ɏ]{4,}", text)} - STOP
        low = re.findall(r"[a-z]{3,}", text)
        self.pairs.update(zip(low, low[1:]))
        self.words.append(content)
        self.chunk_doc.append(doc)
        self.df.update(content)
        for m in _TOKEN.finditer(text):
            tok = m.group(0)
            if tok.islower() and tok.isalpha() and (len(tok) < 6 or is_common(tok)):
                continue                      # most words: nothing to do
            if len(tok) >= 3 and tok[-1] == "s" and tok[:-1].isupper():
                tok = tok[:-1]                # GUVs -> GUV
            pieces = [(tok, m.start())]
            if "-" in tok or "/" in tok:      # keep Lennard-Jones, TIP4P/2005, Amber99SB-ILDN; split ARA-enriched
                parts = re.split(r"[-/]", tok)
                kinds = [classify(p) for p in parts]
                if not (classify(tok) == "name" and "-" in tok) and not all(
                        k in ("acro", "mixed") or p.isdigit() for k, p in zip(kinds, parts)):
                    pieces, off = [], m.start()
                    for p in parts:
                        if p:
                            pieces.append((p, text.find(p, off)))
                            off = pieces[-1][1] + len(p)
            for p, start in pieces:
                k = classify(p)
                if k is None or (k == "name" and (skip_names or _initial(text, start))):
                    continue
                key = norm_term(p)
                self.count[key] += 1
                self.forms[key][p] += 1
                self.docs[key].add(doc)
                if len(self.chunks[key]) < 40 and self.per_doc[key, doc] < 6 and (
                        not self.chunks[key] or self.chunks[key][-1] != ci):
                    self.chunks[key].append(ci)
                    self.per_doc[key, doc] += 1
        for m in _DEF.finditer(text):
            acro = m.group(1)
            before = re.findall(r"[A-Za-z][\w\-]*", text[max(0, m.start() - 90):m.start()])
            long = _expansion(" ".join(before[-8:]), acro)
            if long:
                if acro.endswith("s") and acro[:-1].isupper():
                    acro = acro[:-1]
                self.means[norm_term(acro)][long.lower()] += 1

    def select(self, min_count: dict, min_docs: dict, source: str, one_doc=(3, 6)) -> list:
        """Terms seen often enough. one_doc: what a term found in one document only needs (names and acronyms,
        other kinds)."""
        out = []
        # plural acronyms (RDFs, EVs) count for the singular
        for key in list(self.count):
            if key.endswith("s") and key[:-1] in self.count and \
                    classify(self.forms[key[:-1]].most_common(1)[0][0]) in ("acro", "mixed"):
                self.count[key[:-1]] += self.count.pop(key)
                self.docs[key[:-1]] |= self.docs.pop(key, set())
                self.chunks[key[:-1]] = (self.chunks[key[:-1]] + self.chunks.pop(key, []))[:40]
        for key, n in self.count.items():
            form = self.forms[key].most_common(1)[0][0]
            k = classify(form)
            if k is None:
                continue
            nd = len(self.docs[key])
            if k == "acro?":                          # an acronym that is also a word (POPS, not OPEN)
                if n < 6 or n < 3 * nd or n < 3 * self.df.get(_stem(key), 0):
                    continue
                k = "acro"
            if k == "rare" and self._artifact(key, n):
                continue
            if n < min_count[k] or nd < min_docs[k]:
                continue
            if nd < 2 and n < (one_doc[0] if k in ("name", "acro") else one_doc[1]):
                continue
            m = re.fullmatch(r"(.*[a-z])(\d{1,3})", key)
            if m and nd < 2 and self.count.get(m.group(1), 0) >= 2:
                continue                              # ECCions81: a citation number glued to a word
            fuzzy = True
            means = self.means.get(key)
            out.append({"term": form, "kind": k, "source": source, "n": n, "docs": nd,
                        "weight": round(math.log2(1 + n) * (1 + 0.5 * math.log2(nd)), 3),
                        "means": means.most_common(1)[0][0] if means else "", "fuzzy": fuzzy,
                        "related": self._related(key)})
        return out

    def _artifact(self, w: str, n: int) -> bool:
        """A PDF artifact rather than a term: two words run together that are mostly written apart (freeenergy,
        longrange), or a typo of a frequent word (trated)."""
        for cut in range(3, len(w) - 2):
            a, b = w[:cut], w[cut:]
            if is_common(a) and is_common(b) and self.pairs.get((a, b), 0) > n:
                return True
        letters = "abcdefghijklmnopqrstuvwxyz"
        edits = {w[:i] + w[i + 1:] for i in range(len(w))} | \
                {w[:i] + c + w[i + 1:] for i in range(len(w)) for c in letters} | \
                {w[:i] + c + w[i:] for i in range(len(w) + 1) for c in letters} | \
                {w[:i] + w[i + 1] + w[i] + w[i + 2:] for i in range(len(w) - 1)}
        return any(e != w and is_common(e) and self.df.get(_stem(e), 0) >= max(10, 10 * n) for e in edits)

    def _related(self, key: str, k: int = 15) -> list:
        """Words typical of the passages that use the term (stemmed): evidence that the talk is about it."""
        n = max(1, len(self.words))
        chunks = self.chunks.get(key, ())
        c = Counter()
        for ci in chunks:
            c.update(self.words[ci])
        own = {_stem(w) for w in key.split()}
        floor = min(5, max(2, n // 250))
        if len(chunks) < 3:
            return []                                # too few passages to tell what goes with the term
        scored = [(cnt / len(chunks) * math.log(n / (1 + self.df[w])), w) for w, cnt in c.items()
                  if w not in own and floor <= self.df[w] < 0.8 * n and cnt >= 2]
        return [w for _, w in sorted(scored, reverse=True)[:k]]


def _stem(w: str) -> str:
    """Crude, for context overlap only: membranes, membrane -> membra; constrained, constraint -> constr."""
    if len(w) > 6:
        return w[:6]
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w


def _looks_like_refs(text: str) -> bool:
    return (len(re.findall(r"\b(?:19[5-9]\d|20[0-4]\d)\b", text)) >= 6
            or len(re.findall(r"\bdoi\b|https?://|et al\.", text, re.I)) >= 4)


def _surname(author: str) -> str:
    a = author.strip()
    if "," in a:
        return a.split(",")[0].strip()
    return a.split()[-1] if a.split() else ""


# ---------------------------------------------------------------------------------------------- the index
class _Index:
    """Everything candidates() needs, built in one go from the merged entries and swapped in atomically."""

    def __init__(self, entries: list):
        self.entries = entries
        self.forms: list = []                     # (entry index, fine key, coarse key, is_heard, number of grams)
        self.exact: dict = defaultdict(list)      # coarse key -> form ids
        self.dels: dict = defaultdict(set)        # deletion of a coarse key -> coarse keys
        self.grams: dict = defaultdict(list)      # coarse trigram -> form ids (for unsure words)
        self.heard: dict = {}                     # normalised heard phrase -> entry index
        self.surface: dict = {}                   # surface_key(term) -> entry index
        self.ident: dict = {}                     # ident(term) -> entry index
        self.single: set = set()                  # one-word terms, lowercase (to see domain talk in context)
        self.related: list = []
        self.keylen: list = []                    # longest spoken form per entry
        self.spelled: dict = defaultdict(list)    # rhyme pattern of an acronym's letters -> entry indexes
        for ei, e in enumerate(entries):
            self.surface[surface_key(e["term"])] = ei
            self.ident[ident(e["term"])] = ei
            if " " not in e["term"].strip():
                self.single.add(norm_term(e["term"]))
            self.related.append(frozenset(e.get("related") or ()))
            for h in e.get("heard") or ():
                self.heard[_heard_norm(h)] = ei
            spoken = spoken_forms(e["term"])
            self.keylen.append(max((len(k) for k in spoken), default=0))
            if e.get("kind") == "acro" and re.fullmatch(r"[A-Z]{2,6}", e["term"]):
                self.spelled[_lpattern(e["term"])].append(ei)
            keys = [(k, False) for k in (spoken if e.get("fuzzy", True) else [])]
            keys += [(k, True) for h in e.get("heard") or () for k in _heard_keys(h)]
            for fine, is_heard in dict.fromkeys(keys):
                c = coarse(fine)
                if len(c) < 3:
                    continue
                fid = len(self.forms)
                g = _grams(c)
                self.forms.append((ei, fine, c, is_heard, len(g)))
                self.exact[c].append(fid)
                for d in _deletes(c, _depth(len(c))):
                    if d != c:
                        self.dels[d].add(c)
                for x in g:
                    self.grams[x].append(fid)
        self.spelled = dict(self.spelled)
        self.exact = dict(self.exact)
        self.dels = dict(self.dels)
        self.grams = dict(self.grams)
        self._forms_of = defaultdict(list)
        for f in self.forms:
            self._forms_of[f[0]].append(f[1])
        self._forms_of = dict(self._forms_of)

    def forms_of(self, ei: int) -> list:
        return self._forms_of.get(ei, [])

    def lookup(self, c: str) -> set:
        """Form ids whose coarse key is within the deletion distance of c."""
        keys = set()
        for d in _deletes(c, _depth(len(c))):
            if d in self.exact:
                keys.add(d)
            keys |= self.dels.get(d, set())
        return {fid for k in keys for fid in self.exact.get(k, ())}

    def lookup_grams(self, c: str, need: float = 0.5) -> set:
        """Forms sharing many sound trigrams with c (for words the recogniser was unsure about)."""
        g = _grams(c)
        hits = Counter()
        for x in g:
            hits.update(self.grams.get(x, ()))
        out = set()
        lc = len(c)
        for fid, n in hits.items():
            f = self.forms[fid]
            if 2 * n / (len(g) + f[4]) >= need and 0.6 <= len(f[2]) / lc <= 1.6:
                out.add(fid)
        return out


def _variant(heard: str, forms: list) -> bool:
    """Is the heard word another form of the term (a shared beginning or end of most of the shorter key)?"""
    for f in forms:
        a, b = (heard, f) if len(heard) <= len(f) else (f, heard)
        if len(a) < 4:
            continue
        if len(os.path.commonprefix([a, b])) >= 0.7 * len(a) or a in b:
            return True                                 # electronic ~ Elektronika; membranes ~ biomembranes, lipids ~ Slipids
    return False


def _grams(c: str) -> set:
    p = f"^{c}$"
    return {p[i:i + 3] for i in range(len(p) - 2)}


def _heard_norm(h: str) -> str:
    return " ".join(fold(w).lower() for w in _WORD.findall(h))


def _heard_keys(h: str) -> list:
    keys = [""]
    for w in _WORD.findall(h):
        keys = [a + b for a in keys for b in _piece_keys(w, True)][:4]
    return [_squash(k) for k in keys if k]


# ---------------------------------------------------------------------------------------------- Lexicon
class Lexicon:
    """The dictionary: one per profile (folder = config.LOG_DIR/"profiles"/<profile>/lexicon).
    Files there: auto.json (terms found in the papers and meetings, with the fingerprint of those sources) and
    custom.json (the user's words, heard forms learned from edits, auto terms the user removed)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.auto: list = []          # from the papers and meetings (cached)
        self.prep_terms: list = []    # from the brief and the files of the current prep (memory only)
        self.custom: dict = {}        # norm term -> {"term", "heard", "added", "via"}
        self.removed: set = set()
        self.extra_heard: dict = {}   # norm term -> heard forms for terms that aren't custom
        self.fingerprint = ""
        self.counts: dict = {}
        self.timing: dict = {}
        _load_common(self.folder)
        d = self._read("custom.json")
        for t in d.get("terms") or []:
            if isinstance(t, dict) and str(t.get("term", "")).strip():
                self.custom[ident(t["term"])] = t
        self.removed = set(d.get("removed") or [])
        self.extra_heard = d.get("heard") or {}
        cache = self._read("auto.json")
        if cache.get("version") == VERSION:
            self.auto, self.fingerprint = cache.get("terms") or [], cache.get("fingerprint", "")
            self.counts = cache.get("counts") or {}
        self._idx = _Index([])
        self._reindex()

    # ------------------------------------------------------------ storage
    def _read(self, name: str) -> dict:
        try:
            v = json.loads((self.folder / name).read_text())
            return v if isinstance(v, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, name: str, data: dict) -> None:
        tmp = self.folder / f".{name}.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=0))
        os.replace(tmp, self.folder / name)

    def _save_custom(self) -> None:
        self._write("custom.json", {"terms": list(self.custom.values()), "removed": sorted(self.removed),
                                    "heard": self.extra_heard})

    # ------------------------------------------------------------ build
    @staticmethod
    def _fingerprint(retriever) -> str:
        h = hashlib.sha1(f"v{VERSION}".encode())
        for corpus in (getattr(retriever, "papers", None), getattr(retriever, "meetings", None)):
            docs = corpus.docs if corpus is not None else []
            h.update(f"|{len(docs)}|{sum(len(d.get('text', '')) for d in docs)}|".encode())
            for d in docs[:3] + docs[-3:]:
                h.update((d.get("text", "")[:200] + d.get("title", "")).encode("utf-8", "ignore"))
        return h.hexdigest()[:16]

    def build(self, retriever, prep=None) -> dict:
        """Automatic terms from the papers index, earlier meetings, the brief and the prep files. The papers and
        meetings part is cached with a fingerprint of those sources, so a restart only reads auto.json.
        prep: a prep.Prep (with .brief and .files), a brief dict, or None. Returns counts per source and timing."""
        t0 = time.time()
        fp = self._fingerprint(retriever)
        cached = fp == self.fingerprint and bool(self.auto)
        changed = not cached
        if not cached:
            papers = self._from_papers(retriever)
            meetings = self._from_meetings(retriever)
            auto = _merge_lists(papers + meetings)
            auto.sort(key=lambda e: -e["weight"])
            auto = auto[:MAX_TERMS]
            self.counts = {"papers": sum(e["source"] == "papers" for e in auto),
                           "meetings": sum(e["source"] == "meetings" for e in auto)}
            self._write("auto.json", {"version": VERSION, "fingerprint": fp, "built_at": time.time(),
                                      "build_s": round(time.time() - t0, 2), "counts": self.counts,
                                      "terms": auto})
            with self._lock:
                self.auto, self.fingerprint = auto, fp
        t1 = time.time()
        prep_terms = self._from_prep(prep) if prep is not None else []
        if prep_terms != self.prep_terms:
            with self._lock:
                self.prep_terms = prep_terms
            changed = True
        if changed:
            self._reindex()
        self.timing = {"sources_s": round(t1 - t0, 3), "prep_s": round(time.time() - t1, 3),
                       "index_s": self.timing.get("index_s"), "cached": cached}
        counts = dict(self.counts)
        counts.update({"brief": sum(e["source"] == "brief" for e in prep_terms),
                       "files": sum(e["source"] == "files" for e in prep_terms),
                       "custom": len(self.custom), "total": len(self._idx.entries),
                       "seconds": round(time.time() - t0, 3), "cached": cached})
        return counts

    def _from_papers(self, retriever) -> list:
        corpus = getattr(retriever, "papers", None)
        if corpus is None or not corpus.docs:
            return []
        scan = _Scan()
        for d in corpus.docs:
            text = d.get("text", "")
            if _looks_like_refs(text):
                continue
            scan.add(text, d.get("title") or d.get("label", ""))
        for title in {d.get("title", "") for d in corpus.docs}:
            scan.add(title, title)
        out = scan.select({"acro": 3, "mixed": 4, "name": 3, "rare": 3}, {"acro": 1, "mixed": 2, "name": 1, "rare": 2},
                          "papers")
        # the papers' authors: the names the group says
        names = self._authors()
        known = {norm_term(e["term"]) for e in out}
        for name, n in names.items():
            key = norm_term(name)
            if key in known or n < 2 or is_common(key.replace("-", "")):
                continue
            out.append({"term": name, "kind": "name", "source": "papers", "n": n, "docs": n,
                        "weight": round(math.log2(1 + n) * 1.5, 3), "means": "", "related": [],
                        "fuzzy": not is_proper(key)})
        return out

    @staticmethod
    def _authors() -> Counter:
        """Surnames of the papers' authors (from the index's own papers list), counted over papers."""
        try:
            from . import config
            root = config.MACRAE_INDEX
            man = json.loads((root / "manifest.json").read_text())
            papers = json.loads((root / man["files"]["papers"]).read_text())
        except Exception:
            return Counter()
        c = Counter()
        for p in papers if isinstance(papers, list) else papers.values():
            for a in str(p.get("authors", "")).split(";"):
                s = _surname(a)
                if len(s) >= 3 and _NAME.match(s):
                    c[s] += 1
        return c

    def _from_meetings(self, retriever) -> list:
        corpus = getattr(retriever, "meetings", None)
        if corpus is None or not corpus.docs:
            return []
        scan = _Scan()
        labels = Counter()
        for d in corpus.docs:
            text = d.get("text", "")
            for m in re.finditer(r"(?:^|[.!?]\s+)([A-ZÀ-Þ][\w\-]+(?: [A-ZÀ-Þ][\w\-]+)?):", text):
                low = fold(m.group(1)).lower()
                if low not in _ROLES and len(low) >= 3 and not all(is_common(w) for w in low.split()):
                    labels[m.group(1)] += 1
            scan.add(re.sub(r"(?:^|(?<=[.!?] ))[A-Z][\w\-]+(?: [A-Z][\w\-]+)?: ", "", text), d.get("meeting") or "")
        for title in {d.get("title", "") for d in corpus.docs}:
            scan.add(title, title)
        out = scan.select({"acro": 1, "mixed": 1, "name": 1, "rare": 2}, {"acro": 1, "mixed": 1, "name": 1, "rare": 1},
                          "meetings", one_doc=(1, 2))
        known = {norm_term(e["term"]) for e in out}
        for name, n in labels.items():
            if norm_term(name) not in known:
                out.append({"term": name, "kind": "name", "source": "meetings", "n": n, "docs": 1,
                            "weight": round(math.log2(1 + n) * 2, 3), "means": "", "related": [], "fuzzy": True})
        for e in out:
            e["weight"] = round(e["weight"] * 1.5, 3)   # said in this group's meetings: likely again
        return out

    def _from_prep(self, prep) -> list:
        brief = prep if isinstance(prep, dict) else getattr(prep, "brief", None) or {}
        out = []
        for t in list(brief.get("terms") or []):
            for piece in _split_term(str(t)):
                out.append(_entry(piece, "brief", 6.0))
        for p in brief.get("people") or []:
            name = re.sub(r"\(.*?\)", "", str(p)).strip()
            words = [w for w in re.findall(r"[^\W\d_][\w\-'’]*", name) if w[0].isupper()]
            if words and len(words) <= 3 and not all(fold(w).lower() in _ROLES for w in words):
                out.append(_entry(" ".join(words), "brief", 6.0, kind="name"))
        texts = []
        for f in getattr(prep, "files", None) or []:
            texts += [t for _, t in f.get("pages") or []]
        for extra in (getattr(prep, "note", ""), getattr(prep, "title", "")):
            if extra:
                texts.append(extra)
        if texts:
            scan = _Scan()
            for i, t in enumerate(texts):
                for piece in [t[j:j + 3000] for j in range(0, len(t), 3000)]:
                    if not _looks_like_refs(piece):
                        scan.add(piece, str(i))
            files = scan.select({"acro": 2, "mixed": 2, "name": 2, "rare": 2}, {"acro": 1, "mixed": 1, "name": 1, "rare": 1},
                                "files", one_doc=(2, 2))
            for e in files:
                e["weight"] = round(e["weight"] * 2, 3)
            out += files
        return [e for e in _merge_lists(out) if e["term"]]

    # ------------------------------------------------------------ merged view
    def _reindex(self) -> None:
        t0 = time.time()
        with self._lock:
            entries = _merge_lists(
                [dict(e, source="custom", weight=8.0, kind=e.get("kind") or _kind_of(e["term"]),
                      fuzzy=True, related=e.get("related") or []) for e in self.custom.values()]
                + self.prep_terms + self.auto, removed=self.removed)
            for e in entries:
                h = self.extra_heard.get(ident(e["term"]))
                if h:
                    e["heard"] = list(dict.fromkeys(list(e.get("heard") or []) + h))
                if e["source"] not in ("custom", "brief") and e.get("fuzzy", True):
                    e["fuzzy"] = _fuzzy_ok(e)
            idx = _Index(entries)
        self._idx = idx
        self.timing["index_s"] = round(time.time() - t0, 3)

    def add(self, term: str, heard=(), source: str = "custom", via: str = "user") -> None:
        term = re.sub(r"\s+", " ", term).strip()
        if not term:
            return
        key = ident(term)
        with self._lock:
            cur = self.custom.get(key) or {"term": term, "heard": [], "added": time.time(), "via": via}
            cur["term"] = term if via == "user" or not cur.get("term") else cur["term"]
            cur["heard"] = list(dict.fromkeys(list(cur.get("heard") or []) +
                                              [h.strip() for h in heard if h and h.strip() and ident(h) != key]))
            self.custom[key] = cur
            self.removed.discard(key)
            self._save_custom()
        self._reindex()

    def remove(self, term: str) -> None:
        key = ident(term)
        with self._lock:
            self.custom.pop(key, None)
            self.extra_heard.pop(key, None)
            if any(ident(e["term"]) == key for e in self.auto + self.prep_terms):
                self.removed.add(key)
            self._save_custom()
        self._reindex()

    def terms(self, limit: int | None = None) -> list:
        """[{"term", "source", "weight", "heard", "kind", "means"}], the user's own first, then by weight."""
        order = {s: i for i, s in enumerate(SOURCES)}
        es = sorted(self._idx.entries, key=lambda e: (e["source"] != "custom", -e["weight"], order.get(e["source"], 9)))
        out = [{"term": e["term"], "source": e["source"], "weight": round(e["weight"], 2),
                "heard": list(e.get("heard") or []), "kind": e.get("kind", ""), "means": e.get("means", "")}
               for e in es]
        return out[:limit] if limit else out

    def lookup(self, term: str) -> dict | None:
        """The entry of a term, by its identity (TIP4P-2005 finds TIP4P/2005)."""
        i = self._idx.ident.get(ident(term))
        return self._idx.entries[i] if i is not None else None

    def said_terms(self, words) -> set:
        """Dictionary terms among words, as written (pops is not POPS): {norm_term}."""
        idx, out = self._idx, set()
        for w in words:
            if w.lower() in STOP:
                continue
            i = idx.surface.get(surface_key(w))
            if i is not None and (idx.entries[i]["term"] == w or idx.entries[i].get("kind") not in ("acro", "mixed")):
                out.add(norm_term(w))
        return out

    def written_right(self, span: str) -> bool:
        """Is span a dictionary term as it should be written (acronyms in their case)?"""
        i = self._idx.surface.get(surface_key(span))
        if i is None:
            return False
        e = self._idx.entries[i]
        return e["term"] == span or e.get("kind") not in ("acro", "mixed")

    def __len__(self) -> int:
        return len(self._idx.entries)

    # ------------------------------------------------------------ matching
    def candidates(self, text: str, logp=None, tokens=None, k: int = 8, context: str = "", lang: str | None = None,
                   boost=(), domain: float = 0.0) -> list:
        """Words and n-grams of a line that sound like a dictionary term: [{"span", "term", "score", "sim",
        "start", "end", "why", "unsure"}], best first. span is the exact text; start/end are its offsets.
        sim is the sound match (0-1); score adds the evidence that the term was meant: the heard words aren't
        English, the recogniser was unsure (logp/tokens of the machine transcript; this also widens the search),
        the line and context (the lines before) are domain talk, the term is in the brief (boost) or the user's,
        domain (0-1: the caller's estimate that the conversation is technical, see TermFixer), several ordinary
        words that together sound exactly like one term ("car plus"), a number next to a word for a term with
        digits ("charm 36").
        why: "sound", "heard" (a form the user corrected before) or "case" (right word, wrong case: pops -> POPS)."""
        idx = self._idx
        if not idx.entries or not text.strip():
            return []
        words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(text)]
        if not words:
            return []
        if lang is None:
            try:
                from .translate import detect_lang
                lang = detect_lang(text)
            except Exception:
                lang = "en"
        czech = lang == "cs"
        wlogp = _word_logp(text, words, logp, tokens)
        folded = [fold(w).lower().replace("'", "").replace("’", "") for w, _, _ in words]
        common = [is_common(f) or f.isdigit() for f in folded]
        known = [c or is_proper(f) for c, f in zip(common, folded)]    # English words and names the recogniser knows
        single = [len(re.sub(r"[^A-Za-z]", "", fold(w))) == 1 for w, _, _ in words]
        letters = [s1 and (w not in ("a", "A", "I") or (x > 0 and single[x - 1]) or (x + 1 < len(words) and single[x + 1]))
                   for x, ((w, _, _), s1) in enumerate(zip(words, single))]   # "I T C": the I is a letter too
        # evidence from the line and the lines before: domain words, dictionary terms
        ctx_raw = {f for f in folded if f not in STOP}
        if context:
            ctx_raw |= {fold(w).lower().replace("'", "") for w in _WORD.findall(context)} - STOP
        ctx_words = {_stem(w) for w in ctx_raw if len(w) >= 4}
        dom_terms = self.said_terms([w for w, _, _ in words] + _WORD.findall(context or ""))   # domain talk
        boost_set = {norm_term(b) for b in boost}
        keys = [_piece_keys(w, True) for w, _, _ in words]
        out = {}
        n = len(words)
        for i in range(n):
            for j in range(i, min(n, i + 4)):
                if j > i:
                    gap = text[words[j - 1][2]:words[j][1]]
                    if not re.fullmatch(r"[\s\-'/]*", gap) and not (gap == "." and folded[j].isdigit()):
                        break                           # spans don't cross punctuation
                span_f = folded[i:j + 1]
                if (span_f[0] in STOP and not letters[i]) or (span_f[-1] in STOP and not letters[j]) \
                        or all(f.isdigit() for f in span_f):
                    continue
                span = text[words[i][1]:words[j][2]]
                ulp = min(wlogp[i:j + 1]) if wlogp else 0.0
                unsure = ulp <= UNSURE_LOGP
                surf = idx.surface.get(surface_key(span))
                if surf is not None:
                    te = idx.entries[surf]
                    if te["term"] == span or (not unsure and te.get("kind") not in ("acro", "mixed")):
                        continue                        # a term heard right (POPC), or another term: leave it
                span_keys = [""]
                for x in range(i, j + 1):
                    span_keys = [a + b for a in span_keys for b in keys[x]][:4]
                span_keys = [_squash(sk) for sk in span_keys if sk]
                fids = set()
                for sk in span_keys:
                    c = coarse(sk)
                    if len(c) < 3:
                        continue
                    fids |= idx.lookup(c)
                    if unsure and j - i <= 2 and len(c) >= 5:
                        fids |= idx.lookup_grams(c)
                best = {}
                for fid in fids:
                    ei, fine, _, is_heard, _ = idx.forms[fid]
                    sim = max(similarity(sk, fine) for sk in span_keys)
                    if sim > best.get(ei, (0.0,))[0]:
                        best[ei] = (sim, is_heard)
                if all(letters[i:j + 1]) or (j == i and re.fullmatch(r"[A-Z]{2,6}", words[i][0])):
                    spelled = "".join(re.sub(r"[^A-Za-z]", "", fold(words[x][0])) for x in range(i, j + 1))
                    for ei in idx.spelled.get(_lpattern(spelled), ()):
                        ssim = spelled_similarity(spelled, idx.entries[ei]["term"])
                        if ssim >= 0.85 and ssim > best.get(ei, (0.0,))[0]:
                            best[ei] = (ssim, False)    # TCC for ECC, NP fix for NBFIX
                hk = _heard_norm(span)
                heard_hit = idx.heard.get(hk)
                if heard_hit is not None:
                    best[heard_hit] = (1.0, True)
                plain = all(known[x] and not letters[x] for x in range(i, j + 1))   # all English words / names
                for ei, (sim, is_heard) in best.items():
                    tkey = idx.keylen[ei]
                    need = 0.97 if tkey <= 4 else 0.84 if tkey <= 6 else 0.78 if tkey <= 9 else 0.72
                    if unsure:
                        need -= 0.12
                    if plain and idx.entries[ei].get("kind") in ("acro", "mixed"):
                        need = max(need, 0.88 if unsure else 0.95)   # time -> TEM, I'm make -> MAK: no
                    exact_heard = is_heard and sim >= 0.99
                    if sim < need and not exact_heard:
                        continue
                    e = idx.entries[ei]
                    tnorm = norm_term(e["term"])
                    if j > i and tnorm in span_f:
                        continue                        # the span holds the term itself: "metadynamics runs"
                    if surface_key(e["term"]) == surface_key(span):
                        if span == e["term"] or (e.get("kind") == "rare" and span.lower() == e["term"].lower()) \
                                or (span[:1].isupper() and span.lower() == e["term"].lower() and " " in span):
                            continue                    # already right
                        why = "case"
                    else:
                        why = "heard" if is_heard else "sound"
                    if not unsure and j == i and common[i] and e.get("kind") in ("rare", "name", "mixed") \
                            and why == "sound" and sim < 1.0 and _variant(span_keys[0], idx.forms_of(ei)):
                        continue                        # electronic -> Elektronika, membranes -> biomembranes
                    rel = idx.related[ei]
                    ctx = min(1.0, max(0, len(rel & ctx_words) - 1) / 2) if rel else 0.0
                    dom = min(1.0, len(dom_terms - set(span_f) - {tnorm}) / 2)
                    rare = 0.0 if czech else 1.0 if any(not known[x] and not letters[x] for x in range(i, j + 1)) \
                        else 0.7 if any(letters[x] for x in range(i, j + 1)) else 0.0
                    u = 0.8 * max(0.0, min(1.0, (-ulp - 0.2) / 0.8)) if wlogp else 0.0
                    mine = 0.6 if e["source"] in ("custom", "brief", "files") or tnorm in boost_set else 0.0
                    numeric = any(folded[x].isdigit() for x in range(i, j + 1)) and any(ch.isdigit() for ch in e["term"])
                    fused = j > i and sim >= 0.9 and " " not in e["term"].strip() and e.get("kind") != "acro"
                    ev = max(ctx, rare, u, mine, 0.8 * dom, 0.8 * domain, 0.7 if numeric else 0.0,
                             0.3 if fused else 0.0, 1.0 if exact_heard else 0.0)
                    score = sim * (0.55 + 0.45 * ev) - (0.1 if czech else 0.0)
                    cand = {"span": span, "term": e["term"], "score": round(max(0.0, min(1.0, score)), 3),
                            "sim": round(sim, 3), "start": words[i][1], "end": words[j][2], "why": why,
                            "unsure": unsure}
                    old = out.get((ei, i))
                    if old is None or cand["score"] > old["score"] or (
                            cand["score"] == old["score"] and cand["end"] - cand["start"] > old["end"] - old["start"]):
                        out[ei, i] = cand               # per term and start: the best span (the longer on a tie)
        cands = sorted(out.values(), key=lambda c: (-c["score"], c["start"]))
        per_start, per_term, taken, final = Counter(), Counter(), [], []
        for c in cands:                                 # at most three terms for one place, two places for a term
            if per_start[c["start"]] >= 3 or per_term[c["term"]] >= 2:
                continue
            if any(c["term"] == t and c["start"] < b and a < c["end"] for t, a, b in taken):
                continue                                # the same term on an overlapping span
            per_start[c["start"]] += 1
            per_term[c["term"]] += 1
            taken.append((c["term"], c["start"], c["end"]))
            final.append(c)
            if len(final) >= k:
                break
        return final

    def unsure_words(self, text: str, logp=None, tokens=None, below: float = -1.0) -> list:
        """Words Parakeet was unsure about and that aren't ordinary English: [{"word", "logp"}]."""
        words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(text)]
        wlogp = _word_logp(text, words, logp, tokens)
        if not wlogp:
            return []
        return [{"word": w, "logp": round(lp, 2)} for (w, _, _), lp in zip(words, wlogp)
                if lp <= below and not is_common(fold(w).lower().replace("'", "")) and not w.isdigit()]

    # ------------------------------------------------------------ learning
    def learn_from_edit(self, before: str, after: str) -> list:
        """The user corrected a line: words that look like terms join the dictionary, with what was heard."""
        bw = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(before)]
        aw = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(after)]
        if not aw:
            return []
        sm = difflib.SequenceMatcher(None, [fold(w).lower() for w, _, _ in bw], [fold(w).lower() for w, _, _ in aw],
                                     autojunk=False)
        learned = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag not in ("replace", "insert"):
                continue
            new = after[aw[j1][1]:aw[j2 - 1][2]]
            old = before[bw[i1][1]:bw[i2 - 1][2]] if tag == "replace" and i2 > i1 else ""
            if len(new.split()) > 4 or len(old.split()) > 6:
                continue
            if not _termlike(new, sentence_start=(j1 == 0)):
                continue
            self.add(new, [old] if old else [], via="edit")
            learned.append(new)
        # case-only fixes ("pops" -> "POPS") are "equal" for the folded matcher
        for (b, _, _), (a, _, _) in zip(bw, aw) if len(bw) == len(aw) else ():
            if b != a and b.lower() == a.lower() and _termlike(a, False) and a not in learned and a != a.capitalize():
                self.add(a, [b], via="edit")
                learned.append(a)
        return learned


def _termlike(phrase: str, sentence_start: bool) -> bool:
    ws = _WORD.findall(phrase)
    if not ws:
        return False
    for i, w in enumerate(ws):
        f = fold(w).lower().replace("'", "")
        if re.search(r"\d", w) and re.search(r"[A-Za-z]", w):
            return True
        if sum(c.isupper() for c in w) >= 2 or (w[1:] != w[1:].lower()):
            return True
        if not is_common(f) and not is_proper(f) and len(f) >= 3 and not f.isdigit():
            return True                                # a word English doesn't know (solvation)
        if w[0].isupper() and not (i == 0 and sentence_start) and f not in STOP and not is_common(f) \
                and not is_proper(f):
            return True                                # a name English does not know (Melcr)
    return False


def _kind_of(term: str) -> str:
    return classify(term.split()[0]) or ("multi" if " " in term else "custom") if term.split() else "custom"


def _fuzzy_ok(e: dict) -> bool:
    """Common-English terms can't be told from ordinary words by sound."""
    t = e["term"]
    if e.get("kind") in ("acro", "mixed"):
        return True
    ws = [fold(w).lower() for w in _WORD.findall(t)]
    return any(not is_common(w) for w in ws)


def _entry(term: str, source: str, weight: float, kind: str | None = None) -> dict:
    return {"term": term, "source": source, "weight": weight, "kind": kind or _kind_of(term), "means": "",
            "related": [], "fuzzy": True, "n": 1, "docs": 1}


def _split_term(t: str) -> list:
    """'electronic continuum correction (ECC)' -> both; drops numbers-only and very long ones."""
    t = t.strip()
    out = []
    m = re.match(r"(.+?)\s*\((.+?)\)\s*$", t)
    pieces = [m.group(1), m.group(2)] if m else [t]
    for p in pieces:
        p = p.strip(" ,;.")
        if not p or len(p) > 60 or not re.search(r"[A-Za-z]", p) or len(p.split()) > 5:
            continue
        if re.fullmatch(r"[\d.,:/%\s]+", p):
            continue
        out.append(p)
    return out


def _merge_lists(entries: list, removed=()) -> list:
    order = {s: i for i, s in enumerate(SOURCES)}
    merged: dict = {}
    removed = {ident(r) for r in removed}
    for e in entries:
        key = ident(e["term"])
        if not key or key in removed:
            continue
        cur = merged.get(key)
        if cur is None:
            merged[key] = dict(e, heard=list(e.get("heard") or []), related=list(e.get("related") or []))
            continue
        if order.get(e["source"], 9) < order.get(cur["source"], 9):
            keep, other = dict(e), cur
        else:
            keep, other = cur, e
        keep["weight"] = round(max(keep.get("weight", 0), other.get("weight", 0)) + 0.5, 3)
        keep["heard"] = list(dict.fromkeys(list(keep.get("heard") or []) + list(other.get("heard") or [])))
        keep["related"] = list(dict.fromkeys(list(keep.get("related") or []) + list(other.get("related") or [])))[:16]
        keep["means"] = keep.get("means") or other.get("means", "")
        keep["fuzzy"] = keep.get("fuzzy", True) and other.get("fuzzy", True) if keep["source"] not in (
            "custom", "brief") else True
        merged[key] = keep
    return list(merged.values())


def _word_logp(text: str, words: list, logp, tokens) -> list:
    """The lowest token log-probability within each word, when the tokens spell the text; else []."""
    if not logp or not tokens or len(logp) != len(tokens):
        return []
    toks = [t.replace("▁", " ") for t in tokens]
    joined = "".join(toks)
    lead = len(joined) - len(joined.lstrip())
    if joined.strip() != text.strip():
        return []
    shift = lead - (len(text) - len(text.lstrip()))
    out = [0.0] * len(words)
    pos, wi = 0, 0
    for tok, lp in zip(toks, logp):
        a, b = pos - shift, pos + len(tok) - shift
        pos += len(tok)
        if not tok.strip() or not re.search(r"\w", tok):
            continue
        while wi < len(words) and words[wi][2] <= a:
            wi += 1
        x = wi
        while x < len(words) and words[x][1] < b:
            out[x] = min(out[x], float(lp))
            x += 1
    return out


# ---------------------------------------------------------------------------------------------- TermFixer
SYSTEM = """You correct speech-recognition errors in a live transcript of a research conversation (talk, meeting or \
1:1). The recogniser doesn't know the group's vocabulary: acronyms, names and technical terms come out as ordinary \
words that sound alike, e.g. "egg" or "easy C" for ECC, "Pop's" for POPS, "pop C" for POPC, "charm 36" for CHARMM36, \
"Carplus" for Karplus, "Hasu-Lelton" for Haasnoot-Altona.

You get one new line, the lines before it, and dictionary terms that sound like words in the line. Propose a fix only \
when all of these hold:
- the heard words sound like the term when said aloud (acronyms are usually spelled out letter by letter);
- the term fits the sentence and its context, and the heard words make less sense there;
- it repairs a recognition error, not style, grammar or wording.
Never change ordinary words that make sense as they are, Czech words, numbers, or names that aren't in the \
dictionary. A term that is already spelled right needs no fix. When unsure, return no fix.

Answer with JSON only: {"fixes": [{"from": "exact words copied from the line", "to": "the replacement", \
"conf": 0.0-1.0, "why": "a few words"}]}. "from" covers only the misheard words. conf: 0.9-1 = clearly the term \
(sound and context agree); 0.6-0.85 = probably; don't list anything below 0.6. Usually the answer is {"fixes": []} \
or one fix."""


class TermFixer:
    """The smart pass: the fast model checks lines whose words sound like dictionary terms."""

    def __init__(self, llm, lexicon: Lexicon, model: str = "fast", effort: str = "low", think: int = 300,
                 call_at: float = CALL_AT):
        self.llm, self.lexicon = llm, lexicon
        self.model, self.effort, self.think = model, effort, think
        self.call_at = call_at
        self.stats = {"lines": 0, "calls": 0, "fixes": 0, "errors": 0, "seconds": []}
        self.last: dict = {}
        self.domain = 0.0          # running estimate that the conversation is technical (dictionary terms heard)

    def reset(self) -> None:
        """A new conversation (session)."""
        self.domain = 0.0

    def plan(self, seg: dict, machine: dict | None, context: list, brief_terms=()) -> dict | None:
        """What the model should look at for this line (no model call): None when nothing needs checking."""
        text = seg.get("text") or ""
        if not text.strip() or seg.get("edited") or seg.get("hidden") or seg.get("bg"):
            return None
        logp = tokens = None
        if machine and (machine.get("text") or "").strip() == text.strip():
            logp, tokens = machine.get("logp"), machine.get("tokens")
        ctx_text = " ".join(c.get("text", "") for c in context[-4:])
        t0 = time.perf_counter()
        domain = max(self.domain, 0.3 if brief_terms else 0.0)
        cands = self.lexicon.candidates(text, logp=logp, tokens=tokens, context=ctx_text, lang=seg.get("lang"),
                                        boost=brief_terms, domain=domain)
        hits = len(self.lexicon.said_terms(_WORD.findall(text))) + 0.5 * sum(1 for c in cands if c["score"] >= 0.85)
        self.domain = 0.75 * self.domain + 0.25 * min(1.0, hits / 2)
        unsure = self.lexicon.unsure_words(text, logp, tokens) if logp else []
        ms = (time.perf_counter() - t0) * 1000
        call_at = self.call_at + (0.08 if seg.get("lang") == "cs" else 0.0)
        strong = [c for c in cands if c["score"] >= call_at]
        if not strong:
            return None
        return {"text": text, "cands": [c for c in cands if c["score"] >= call_at - 0.15][:6], "unsure": unsure,
                "context": [c.get("text", "") for c in context[-3:]], "brief_terms": list(brief_terms)[:20],
                "lang": seg.get("lang") or "en", "match_ms": round(ms, 2)}

    def messages(self, plan: dict) -> list:
        lex = self.lexicon
        lines = []
        for c in plan["cands"]:
            e = lex.lookup(c["term"]) or {}
            means = f" ({e['means']})" if e.get("means") else ""
            lines.append(f'- "{c["span"]}" -> {c["term"]}{means}  [sound match {c["sim"]:.2f}'
                         + (", recogniser unsure" if c.get("unsure") else "") + "]")
        terms = list(dict.fromkeys([c["term"] for c in plan["cands"]] + list(plan["brief_terms"])))[:24]
        user = ""
        if plan["context"]:
            user += "Lines before:\n" + "\n".join(f"  {t}" for t in plan["context"]) + "\n\n"
        user += f"Line{' (Czech)' if plan['lang'] == 'cs' else ''}: {plan['text']}\n\n"
        user += "Dictionary terms that sound like words in the line:\n" + "\n".join(lines) + "\n"
        if plan["unsure"]:
            user += "\nWords the recogniser was unsure about: " + ", ".join(f'"{u["word"]}"' for u in plan["unsure"]) + "\n"
        if terms:
            user += "\nOther terms expected in this conversation: " + ", ".join(terms) + "\n"
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    async def check(self, seg: dict, machine: dict | None, context: list, brief_terms=()) -> list:
        """[{"from", "to", "conf", "why"}]: "from" is exact words of seg["text"]. Most lines return [] at once."""
        self.stats["lines"] += 1
        plan = self.plan(seg, machine, context, brief_terms)
        self.last = {"plan": plan, "raw": "", "seconds": 0.0}
        if plan is None:
            return []
        from .llm import parse_json
        self.stats["calls"] += 1
        t0 = time.time()
        try:
            raw = await self._ask(self.messages(plan))
        except Exception:
            self.stats["errors"] += 1
            raise
        finally:
            self.stats["seconds"].append(round(time.time() - t0, 2))
            self.stats["seconds"] = self.stats["seconds"][-200:]
        self.last.update(raw=raw, seconds=round(time.time() - t0, 2))
        try:
            data = parse_json(raw)
        except ValueError:
            return []
        fixes = self.validate(plan, data.get("fixes") if isinstance(data, dict) else None)
        self.stats["fixes"] += len(fixes)
        return fixes

    async def _ask(self, messages: list) -> str:
        stream = getattr(self.llm, "stream", None)
        if stream is not None:   # streaming with a first-chunk timeout: a stalled request is sent again
            parts = []
            async for d in stream(messages, model=self.model, effort=self.effort, max_tokens=700, think=self.think,
                                  timeout=30, first_timeout=6):
                parts.append(d)
            return "".join(parts)
        return await self.llm.chat(messages, model=self.model, effort=self.effort, max_tokens=700, think=self.think,
                                   timeout=30)

    def validate(self, plan: dict, fixes) -> list:
        """Keep only fixes that replace words of the line with a term that sounds like them."""
        if not isinstance(fixes, list):
            return []
        text = plan["text"]
        out = []
        for f in fixes:
            if not isinstance(f, dict):
                continue
            src, dst = str(f.get("from") or "").strip(), str(f.get("to") or "").strip()
            try:
                conf = float(f.get("conf", 0))
            except (TypeError, ValueError):
                conf = 0.0
            if not src or not dst or src == dst or len(src.split()) > 6 or conf < 0.5:
                continue
            m = re.search(r"(?<!\w)" + re.escape(src) + r"(?!\w)", text, re.I)
            if m is None:
                continue
            src = m.group(0)                                    # exact words of the line
            if src == dst:
                continue
            if self.lexicon.written_right(src) and not any(c["span"] == src and c.get("unsure") for c in plan["cands"]):
                continue                                        # a dictionary term heard right
            # the replacement must hold candidate terms whose spans overlap what is replaced; any other new
            # word may only be a small word ("INMR" -> "in NMR")
            used = [c for c in plan["cands"] if norm_term(c["term"]) in norm_term(dst)
                    and c["start"] < m.end() and m.start() < c["end"]]
            old_words = {norm_term(w) for w in _WORD.findall(src)}
            term_words = {norm_term(w) for c in used for w in _WORD.findall(c["term"])}
            new = [norm_term(w) for w in _WORD.findall(dst) if norm_term(w) not in old_words | term_words
                   and w not in src.split()]
            if not used:
                if not self.lexicon.lookup(dst):
                    continue                                    # not a dictionary term: not this pass's business
                conf = min(conf, 0.7)                           # a term, but not one the matcher proposed here
            else:
                if len(new) > 1 or any(w not in STOP for w in new):
                    continue                                    # rewrites more than the terms
                if max(c["score"] for c in used) < 0.8:
                    conf = min(conf, 0.84)                      # weak sound match: a card, never automatic
            if plan.get("lang") == "cs":
                conf = min(conf, 0.84)
            out.append({"from": src, "to": dst, "conf": round(conf, 2), "why": str(f.get("why") or "")[:200]})
        return out
