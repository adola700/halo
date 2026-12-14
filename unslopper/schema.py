"""Core schema, control-header formatting, and deterministic evaluators for Controllable Unslopper.

7 orthogonal prompt controls:
  - coverage : int in [50, 100] (standard tiers: 50, 70, 90, 100)
  - audience : eli5 | plain | technical | expert
  - format   : prose | bullets | qa | post | thread
  - tone     : direct | conversational | formal | neutral
  - cut      : light | normal | brutal
  - hype     : off | low | med | high
  - preserve : comma-separated subset of {numbers, code, quotes, names, links} or "none"

Zero external ML dependencies — safe to import locally (<50 MB RAM) and inside Modal GPU jobs.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

VALID_AUDIENCES = ("eli5", "plain", "technical", "expert")
VALID_FORMATS = ("prose", "bullets", "qa", "post", "thread")
VALID_TONES = ("direct", "conversational", "formal", "neutral")
VALID_CUTS = ("light", "normal", "brutal")
VALID_HYPES = ("off", "low", "med", "high")
VALID_PRESERVES = ("numbers", "code", "quotes", "names", "links")

SYSTEM_PROMPT = (
    "You are Unslopper, a precision editor that rewrites bloated AI-generated text into clear, "
    "direct, human writing.\n"
    "Strictly obey the control header `[coverage=... | audience=... | format=... | tone=... | "
    "cut=... | hype=... | preserve=...]`.\n"
    "Rules:\n"
    "1. Preserve the requested % of importance-weighted facts (`coverage=100%` means zero dropped "
    "facts, caveats, or edge cases; `coverage=90%` keeps core ideas & key caveats while cutting minor fluff).\n"
    "2. Never invent facts, numbers, claims, or exaggerations (even when `hype=high`).\n"
    "3. Keep all items listed in `preserve` verbatim.\n"
    "4. Strip AI slop: no throat-clearing intros/outros, no forced bold-colon bullet lists unless "
    "requested, no fake 'It's not X, it's Y' contrasts, no AI clichés ('delve', 'crucial', "
    "'landscape', 'tapestry', 'game-changer', 'buckle up'), and no emojis.\n"
    "5. Output ONLY the rewritten text—no preamble, no meta-commentary."
)


@dataclass(frozen=True)
class ControlConfig:
    coverage: Union[int, str] = 90
    audience: str = "plain"
    format: str = "prose"
    tone: str = "direct"
    cut: str = "normal"
    hype: str = "off"
    preserve: Tuple[str, ...] = ("numbers", "code")

    @property
    def is_auto(self) -> bool:
        return isinstance(self.coverage, str) and self.coverage.strip().lower() == "auto"

    @property
    def numeric_coverage(self) -> int:
        return 95 if self.is_auto else int(self.coverage)

    def validate(self) -> "ControlConfig":
        if isinstance(self.coverage, str) and self.coverage.strip().lower() == "auto":
            cov: Union[int, str] = "auto"
        else:
            cov = max(50, min(100, int(self.coverage)))
        assert self.audience in VALID_AUDIENCES, f"Bad audience: {self.audience}"
        assert self.format in VALID_FORMATS, f"Bad format: {self.format}"
        assert self.tone in VALID_TONES, f"Bad tone: {self.tone}"
        assert self.cut in VALID_CUTS, f"Bad cut: {self.cut}"
        assert self.hype in VALID_HYPES, f"Bad hype: {self.hype}"
        pres = tuple(sorted({p for p in self.preserve if p in VALID_PRESERVES}))
        return ControlConfig(cov, self.audience, self.format, self.tone, self.cut, self.hype, pres)

    def to_header(self) -> str:
        pres_str = ",".join(self.preserve) if self.preserve else "none"
        cov_str = "auto" if self.is_auto else f"{self.coverage}%"
        return (
            f"[coverage={cov_str} | audience={self.audience} | format={self.format} | "
            f"tone={self.tone} | cut={self.cut} | hype={self.hype} | preserve={pres_str}]"
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "coverage": self.coverage,
            "audience": self.audience,
            "format": self.format,
            "tone": self.tone,
            "cut": self.cut,
            "hype": self.hype,
            "preserve": list(self.preserve),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "ControlConfig":
        pres = d.get("preserve", ("numbers", "code"))
        if isinstance(pres, str):
            pres = tuple(x.strip() for x in pres.split(",") if x.strip() and x.strip() != "none")
        else:
            pres = tuple(pres)
        raw_cov = d.get("coverage", 90)
        cov: Union[int, str] = "auto" if str(raw_cov).strip().lower() == "auto" else int(raw_cov)
        return cls(
            coverage=cov,
            audience=str(d.get("audience", "plain")),
            format=str(d.get("format", "prose")),
            tone=str(d.get("tone", "direct")),
            cut=str(d.get("cut", "normal")),
            hype=str(d.get("hype", "off")),
            preserve=pres,
        ).validate()


def build_user_prompt(slop_text: str, cfg: ControlConfig) -> str:
    return f"{cfg.to_header()}\n\n{slop_text.strip()}"


def build_chat_messages(slop_text: str, cfg: ControlConfig, target: Optional[str] = None) -> List[Dict[str, str]]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(slop_text, cfg)},
    ]
    if target is not None:
        msgs.append({"role": "assistant", "content": target.strip()})
    return msgs


# ---------------------------------------------------------------------------
# Deterministic Linguistic, Slop, Pin, Format & Anti-Exaggeration Metrics
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_SENT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.I)

# Curated seed AI-slop lexical clichés (augmented offline by data-driven pre-2022 log-odds table)
SEED_SLOP_PHRASES = [
    "delve", "delving", "delves",
    "tapestry", "testament", "cornerstone", "linchpin", "bedrock",
    "game-changer", "game changer", "game-changing",
    "in today's fast-paced", "in today's digital", "in an era where",
    "in the ever-evolving", "ever-evolving landscape", "rapidly evolving",
    "let's dive in", "let's break this down", "let's unpack", "let's explore",
    "buckle up", "here's the kicker", "here's the wild part", "here's why it matters",
    "without further ado", "it's worth noting", "it is worth noting",
    "it's important to note", "it is important to note",
    "in conclusion", "in summary", "to sum up", "all in all", "ultimately,",
    "needless to say", "at the end of the day", "unlock the full potential",
    "seamless", "seamlessly", "leverage", "leveraging", "robust",
    "holistic", "paradigm shift", "synergy", "foster", "fostering",
    "embark on", "navigate the complexities", "myriad", "plethora",
    "pivotal", "paramount", "crucial role", "vital role",
    "revolutionize", "revolutionizing", "transformative", "groundbreaking",
    "supercharge", "skyrocket", "turbocharge", "mind-blowing",
]

# Structural slop patterns (per 1k words)
_STRUCTURAL_PATTERNS = {
    "bold_colon_bullet": re.compile(r"(?m)^\s*(?:[-*•]|\d+\.)\s+\*\*[^*\n]{2,60}:?\*\*:?\s+"),
    "fake_contrast": re.compile(
        r"\b(?:it'?s|this is|they(?:'re| are)|that'?s)\s+not\s+(?:just|merely|simply|only)\b[^.!?\n]{1,90}\b(?:it'?s|but|—|--)",
        re.I,
    ),
    "throat_clearing_intro": re.compile(
        r"^(?:certainly|sure|absolutely|great question|of course|here(?:'s| is)\s+(?:a|an|the)\s+(?:concise|clear|rewritten|summary|breakdown|overview)|in\s+today'?s)",
        re.I,
    ),
    "summary_outro": re.compile(
        r"(?i)(?:in\s+(?:conclusion|summary)|to\s+summarize|ultimately,\s+understanding|by\s+(?:embracing|leveraging|understanding)\s+these)",
    ),
    "em_dash_crutch": re.compile(r"—|--"),
    "emoji": re.compile(
        "["
        "\U0001F300-\U0001F5FF"
        "\U0001F600-\U0001F64F"
        "\U0001F680-\U0001F6FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA70-\U0001FAFF"
        "\u2600-\u27BF"
        "]+",
        flags=re.UNICODE,
    ),
}

_SUPERLATIVE_INFLATION = re.compile(
    r"\b(?:revolutionary|game[- ]?chang(?:er|ing)|mind[- ]?blowing|unprecedented|insane|massive|10x|100x|guaranteed|flawless|effortless|skyrocket(?:s|ed|ing)?|obliterate(?:s|d)?)\b",
    re.I,
)

_NUM_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:%|x|×|ms|us|ns|s|kb|mb|gb|tb|k|m|b)?(?![A-Za-z_])", re.I)
_URL_RE = re.compile(r"https?://[^\s\])>,\"']+")
_INLINE_CODE_RE = re.compile(r"`([^`\n]{2,80})`")
_FENCED_CODE_RE = re.compile(r"```(?:\w+)?\n([\s\S]*?)```")
_QUOTED_RE = re.compile(r'"([^"\n]{4,120})"')


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = _VOWEL_GROUP_RE.findall(w)
    return max(1, len(groups))


def flesch_kincaid_grade(text: str) -> float:
    words = [w for w in _WORD_RE.findall(text or "") if any(c.isalpha() for c in w)]
    if len(words) < 5:
        return 8.0
    sents = [s for s in _SENT_RE.split(text.strip()) if len(_WORD_RE.findall(s)) >= 2]
    n_sents = max(1, len(sents))
    n_syll = sum(_count_syllables(w) for w in words)
    fkgl = 0.39 * (len(words) / n_sents) + 11.8 * (n_syll / len(words)) - 15.59
    return round(max(0.0, min(22.0, fkgl)), 2)


def structural_slop_metrics(text: str) -> Dict[str, float]:
    wc = max(1, word_count(text))
    scale = 1000.0 / wc
    counts: Dict[str, int] = {}
    for k, pat in _STRUCTURAL_PATTERNS.items():
        if k == "em_dash_crutch":
            # Allow up to 1 em-dash per 150 words; penalize excess
            raw = len(pat.findall(text))
            excess = max(0, raw - max(1, wc // 150))
            counts[k] = excess
        else:
            counts[k] = len(pat.findall(text))
    total_hits = sum(counts.values())
    return {
        **{f"struct_{k}": float(v) for k, v in counts.items()},
        "structural_slop_hits": float(total_hits),
        "structural_slop_per_1k": round(total_hits * scale, 2),
    }


def lexical_antislop_score(text: str, log_odds_table: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Compute lexical AI-slop index per 1,000 words using seed list + optional data-driven n-gram table."""
    low = (text or "").lower()
    wc = max(1, word_count(low))
    scale = 1000.0 / wc

    seed_hits = 0
    for phrase in SEED_SLOP_PHRASES:
        pat = r"\b" + re.escape(phrase) + r"\b" if phrase[-1].isalnum() else re.escape(phrase)
        seed_hits += len(re.findall(pat, low))

    table_score = 0.0
    if log_odds_table:
        toks = _WORD_RE.findall(low)
        for n in (1, 2, 3):
            for i in range(len(toks) - n + 1):
                ng = " ".join(toks[i : i + n])
                w = log_odds_table.get(ng)
                if w:
                    table_score += w

    return {
        "seed_slop_hits": float(seed_hits),
        "seed_slop_per_1k": round(seed_hits * scale, 2),
        "table_antislop_per_1k": round(table_score * scale, 2),
    }


def build_antislop_log_odds_table(
    human_texts: Sequence[str],
    ai_slop_texts: Sequence[str],
    min_ai_count: int = 5,
    min_log_odds: float = 1.0,
    top_k: int = 1500,
) -> Dict[str, float]:
    """Fit pre-2022 human vs AI-slop n-gram excess log-odds strictly on Train split."""
    from collections import Counter

    c_h: Counter = Counter()
    c_a: Counter = Counter()
    tot_h = 0
    tot_a = 0
    for t in human_texts:
        toks = _WORD_RE.findall((t or "").lower())
        tot_h += len(toks)
        for n in (1, 2, 3):
            for i in range(len(toks) - n + 1):
                c_h[" ".join(toks[i : i + n])] += 1
    for t in ai_slop_texts:
        toks = _WORD_RE.findall((t or "").lower())
        tot_a += len(toks)
        for n in (1, 2, 3):
            for i in range(len(toks) - n + 1):
                c_a[" ".join(toks[i : i + n])] += 1

    eps = 1.0
    denom_h = max(1, tot_h) + eps * 10000
    denom_a = max(1, tot_a) + eps * 10000
    scored: List[Tuple[str, float]] = []
    for ng, cnt in c_a.items():
        if cnt < min_ai_count:
            continue
        # Skip pure numeric tokens so domain numbers aren't penalized
        if all(ch.isdigit() or ch in " ._-+" for ch in ng):
            continue
        p_a = (cnt + eps) / denom_a
        p_h = (c_h.get(ng, 0) + eps) / denom_h
        lo = math.log(p_a / p_h)
        if lo >= min_log_odds:
            scored.append((ng, round(lo, 4)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return dict(scored[:top_k])


def _normalize_num(s: str) -> str:
    return s.lower().replace(",", "").replace("×", "x").strip()


def extract_pins(text: str, preserve: Sequence[str]) -> Dict[str, List[str]]:
    pins: Dict[str, List[str]] = {}
    pres_set = set(preserve)
    if "numbers" in pres_set:
        # Keep meaningful numbers (ignore trivial standalone 1/2/3 numbering bullets)
        raw_nums = []
        for m in _NUM_RE.finditer(text):
            val = m.group(0)
            norm = _normalize_num(val)
            # Filter bare list-marker integers 1..9 at line start
            start = m.start()
            line_start = text.rfind("\n", 0, start) + 1
            prefix = text[line_start:start].strip()
            if prefix == "" and norm.isdigit() and int(norm) <= 12 and text[m.end() : m.end() + 1] in (".", ")"):
                continue
            if norm not in raw_nums:
                raw_nums.append(norm)
        pins["numbers"] = raw_nums[:25]
    if "links" in pres_set:
        pins["links"] = list(dict.fromkeys(_URL_RE.findall(text)))[:15]
    if "code" in pres_set:
        inline = [m.strip() for m in _INLINE_CODE_RE.findall(text) if len(m.strip()) >= 2]
        fenced_tokens: List[str] = []
        for blk in _FENCED_CODE_RE.findall(text):
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_().-]{2,40}", blk):
                if tok not in ("def", "return", "import", "from", "class", "for", "while", "if", "else", "true", "false"):
                    fenced_tokens.append(tok)
        pins["code"] = list(dict.fromkeys(inline + fenced_tokens[:10]))[:20]
    if "quotes" in pres_set:
        pins["quotes"] = list(dict.fromkeys(q.strip() for q in _QUOTED_RE.findall(text)))[:10]
    return pins


def pin_survival_score(source: str, output: str, preserve: Sequence[str]) -> Dict[str, float]:
    pins = extract_pins(source, preserve)
    total = 0
    survived = 0
    out_norm = output.lower().replace(",", "").replace("×", "x")
    out_nums = {_normalize_num(m.group(0)) for m in _NUM_RE.finditer(output)}
    out_raw_low = output.lower()

    for kind, items in pins.items():
        for it in items:
            total += 1
            if kind == "numbers":
                # Match either exact normalized number token or bare numeric root
                bare = re.sub(r"[a-z%]+$", "", it)
                if it in out_nums or (bare and bare in out_nums) or it in out_norm:
                    survived += 1
            elif kind == "links":
                if it in output:
                    survived += 1
            elif kind == "code":
                if it in output or it.lower() in out_raw_low:
                    survived += 1
            elif kind == "quotes":
                if it.lower() in out_raw_low:
                    survived += 1

    rate = 1.0 if total == 0 else survived / total
    return {"pin_total": float(total), "pin_survived": float(survived), "pin_survival_rate": round(rate, 4)}


def anti_exaggeration_score(source: str, output: str) -> Dict[str, float]:
    """Detect ungrounded superlatives or invented numeric multipliers/percentages in output."""
    src_low = source.lower()
    out_low = output.lower()

    src_sup = set(m.group(0).lower() for m in _SUPERLATIVE_INFLATION.finditer(src_low))
    out_sup = [m.group(0).lower() for m in _SUPERLATIVE_INFLATION.finditer(out_low)]
    invented_sup = [w for w in out_sup if w not in src_sup]

    src_nums = {_normalize_num(m.group(0)) for m in _NUM_RE.finditer(source)}
    # Check for invented multipliers (e.g. 10x) or % values not in source
    invented_quant = 0
    for m in re.finditer(r"\b\d+(?:\.\d+)?(?:%|x|×)\b", out_low):
        tok = _normalize_num(m.group(0))
        bare = re.sub(r"[%x]$", "", tok)
        if tok not in src_nums and bare not in src_nums:
            invented_quant += 1

    violations = len(invented_sup) + invented_quant
    return {
        "invented_superlatives": float(len(invented_sup)),
        "invented_quantifiers": float(invented_quant),
        "exaggeration_violations": float(violations),
    }


def format_compliance_score(output: str, target_format: str) -> float:
    """Return 1.0 for clean compliance, partial credit or 0.0 on format mismatch."""
    txt = (output or "").strip()
    if not txt:
        return 0.0
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    bullet_lines = [ln for ln in lines if re.match(r"^(?:[-*•]|\d+[.)])\s+", ln)]
    qa_lines = [ln for ln in lines if re.match(r"^(?:Q\d*:|A\d*:|\*\*Q|\*\*A|Question:|Answer:)", ln, re.I)]
    thread_markers = [ln for ln in lines if re.match(r"^(?:\d+/\d*|\d+\))\s+", ln)]
    wc = word_count(txt)

    if target_format == "prose":
        if len(bullet_lines) == 0:
            return 1.0
        return max(0.0, 1.0 - 0.35 * len(bullet_lines))
    if target_format == "bullets":
        if len(bullet_lines) >= 2 and len(bullet_lines) >= 0.4 * len(lines):
            return 1.0
        return 0.5 if len(bullet_lines) >= 1 else 0.0
    if target_format == "qa":
        if len(qa_lines) >= 2:
            return 1.0
        return 0.5 if ("?" in txt and len(lines) >= 2) else 0.0
    if target_format == "post":
        # Tight single social post: short-to-medium, no sprawling multi-section markdown headers
        has_headers = any(ln.startswith("#") for ln in lines)
        if wc <= 260 and not has_headers and len(thread_markers) == 0:
            return 1.0
        if wc <= 360 and not has_headers:
            return 0.6
        return 0.2
    if target_format == "thread":
        if len(thread_markers) >= 2:
            return 1.0
        # Also accept clearly separated short punchy blocks (3+ short paragraphs)
        paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if p.strip()]
        if len(paras) >= 3 and all(word_count(p) <= 90 for p in paras):
            return 0.85
        return 0.2
    return 1.0


def evaluate_deterministic(
    source: str,
    output: str,
    cfg: ControlConfig,
    antislop_table: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Bundle all fast deterministic checks into one flat dict."""
    sw = max(1, word_count(source))
    ow = word_count(output)
    comp_ratio = sw / max(1, ow)
    out = {
        "src_words": float(sw),
        "out_words": float(ow),
        "compression_ratio": round(comp_ratio, 3),
        "fkgl": flesch_kincaid_grade(output),
        "format_compliance": round(format_compliance_score(output, cfg.format), 3),
    }
    out.update(structural_slop_metrics(output))
    out.update(lexical_antislop_score(output, antislop_table))
    out.update(pin_survival_score(source, output, cfg.preserve))
    out.update(anti_exaggeration_score(source, output))
    return out


# ---------------------------------------------------------------------------
# Verifiable Reward Function (Shared by Rejection Sampling, GRPO & Analysis)
# ---------------------------------------------------------------------------

def compute_unslopper_reward(
    source: str,
    output: str,
    cfg: ControlConfig,
    weighted_claim_recall: float,
    claim_precision: float,
    base_ppl: Optional[float] = None,
    antislop_table: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Compute scalar verifiable reward in [-1.0, 1.0] + full diagnostics.

    Design principles:
      - Exact coverage calibration (no silent drops at 100%, no lazy 100%-copying at 90% / 70%)
      - Hard faithfulness + pin-survival + anti-exaggeration veto
      - Smooth compression bonus ONLY AFTER target coverage is met
      - Anti-slop penalty + Base-LM PPL Goldilocks band (blocks AI slop AND telegraphic soup)
    """
    det = evaluate_deterministic(source, output, cfg, antislop_table)
    ow = det["out_words"]
    sw = det["src_words"]

    # Empty / degenerate guard
    if ow < 4 or ow > max(120, int(sw * 1.15)):
        return {
            "reward": -1.0,
            "vetoed": 1.0,
            "veto_mult": 0.0,
            "r_cov": 0.0,
            "r_compact": 0.0,
            "r_clean": 0.0,
            "r_fmt": det["format_compliance"],
            "r_ppl": 0.0,
            "weighted_claim_recall": 0.0,
            "claim_precision": 0.0,
            "cov_abs_err": 1.0,
            "base_ppl": round(base_ppl, 3) if base_ppl is not None else -1.0,
            **det,
        }

    # 1. Hard Faithfulness, Pin & Anti-Exaggeration Veto
    #    - Hallucinated claims (precision < 0.90) -> severe penalty
    #    - Dropped locked pins when preserve is set -> severe penalty
    #    - Exaggerated numbers/superlatives -> severe penalty
    veto_mult = 1.0
    if claim_precision < 0.88:
        veto_mult *= max(0.0, (claim_precision - 0.5) / 0.38)
    if det["pin_total"] > 0 and det["pin_survival_rate"] < 0.95:
        veto_mult *= max(0.0, det["pin_survival_rate"] ** 3)
    if det["exaggeration_violations"] > 0:
        veto_mult *= max(0.0, 1.0 - 0.5 * det["exaggeration_violations"])

    # 2. Coverage Calibration Reward in [0, 1]
    cov_num = cfg.numeric_coverage
    target = cov_num / 100.0
    err = weighted_claim_recall - target
    if cfg.is_auto or cov_num >= 99:
        # At 100% / auto: asymmetric sharp penalty for dropping core facts
        r_cov = math.exp(-12.0 * max(0.0, target - weighted_claim_recall))
    else:
        # At 90% / 70% / 50%: tolerate +0.03 above target, penalize under-coverage harder than slight over-coverage
        if err < 0:
            r_cov = math.exp(-10.0 * abs(err))
        else:
            over = max(0.0, err - 0.03)
            r_cov = math.exp(-4.0 * over)

    # 3. Compression Density Bonus (only earned proportionally to coverage satisfaction!)
    #    Expected ratio scales gently with cut & coverage
    len_ratio = ow / max(1.0, sw)
    if cfg.cut == "brutal":
        len_pen = 0.55 * len_ratio
    elif cfg.cut == "light":
        len_pen = 0.20 * len_ratio
    else:
        len_pen = 0.38 * len_ratio
    r_compact = max(0.0, min(1.0, 1.0 - len_pen))

    # 4. Anti-Slop & Format Adherence
    slop_pen = (
        0.04 * det["structural_slop_per_1k"]
        + 0.05 * det["seed_slop_per_1k"]
        + 0.008 * det["table_antislop_per_1k"]
    )
    r_clean = math.exp(-min(5.0, slop_pen))
    r_fmt = det["format_compliance"]

    # 5. Base-LM Perplexity Goldilocks Band (blocks low-PPL slop <6 AND telegraphic soup >40)
    r_ppl = 1.0
    if base_ppl is not None and base_ppl > 0:
        if base_ppl < 6.0:
            r_ppl = max(0.4, base_ppl / 6.0)
        elif base_ppl > 38.0:
            r_ppl = math.exp(-0.04 * (base_ppl - 38.0))

    raw = (
        0.46 * r_cov
        + 0.20 * r_cov * r_compact
        + 0.16 * r_clean
        + 0.10 * r_fmt
        + 0.08 * r_ppl
    )
    final_reward = veto_mult * raw - (1.0 - veto_mult) * 0.5
    return {
        "reward": round(float(final_reward), 4),
        "vetoed": 1.0 if veto_mult < 0.5 else 0.0,
        "veto_mult": round(veto_mult, 4),
        "r_cov": round(r_cov, 4),
        "r_compact": round(r_compact, 4),
        "r_clean": round(r_clean, 4),
        "r_fmt": round(r_fmt, 4),
        "r_ppl": round(r_ppl, 4),
        "weighted_claim_recall": round(weighted_claim_recall, 4),
        "claim_precision": round(claim_precision, 4),
        "cov_abs_err": round(abs(weighted_claim_recall - target), 4),
        "base_ppl": round(base_ppl, 3) if base_ppl is not None else -1.0,
        **det,
    }
