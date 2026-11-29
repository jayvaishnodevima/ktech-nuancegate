"""Small TF-IDF exemplar model plus explicit safety and slot rules."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


class ConfigError(ValueError):
    pass


def features(text: str) -> Counter[str]:
    normalized = text.casefold()
    words = re.findall(r"\b\w+\b", normalized, re.UNICODE)
    result: Counter[str] = Counter()
    for word in words:
        result["w:" + word] += 1
    for left, right in zip(words, words[1:]):
        result["b:" + left + " " + right] += 1
    # Character features help with small spelling differences. The boundary
    # markers prevent unrelated substrings from dominating short requests.
    for word in words:
        padded = "^" + word + "$"
        for size in (3, 4):
            for i in range(max(0, len(padded) - size + 1)):
                result["c:" + padded[i : i + size]] += 1
    return result


def vector(counts: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    weighted = {key: (1 + math.log(value)) * idf.get(key, 0.0) for key, value in counts.items() if key in idf}
    norm = math.sqrt(sum(x * x for x in weighted.values()))
    return {key: value / norm for key, value in weighted.items()} if norm else {}


def similarity(left: dict[str, float], right: dict[str, float]) -> float:
    return sum(value * right.get(key, 0.0) for key, value in left.items())


def load_config(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load config: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ConfigError("Config must declare version 1")
    thresholds = data.get("thresholds", {})
    if not isinstance(thresholds, dict) or set(thresholds) - {"min_similarity", "min_margin"}:
        raise ConfigError("Invalid thresholds")
    for key, default in (("min_similarity", 0.3), ("min_margin", 0.05)):
        value = thresholds.get(key, default)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ConfigError(f"{key} must be between 0 and 1")
    intents = data.get("intents")
    if not isinstance(intents, list) or len(intents) < 2:
        raise ConfigError("At least two intents are required")
    names: set[str] = set()
    examples: set[str] = set()
    for item in intents:
        if not isinstance(item, dict) or set(item) - {"name", "examples", "requires", "blocks", "slots"}:
            raise ConfigError("Invalid intent")
        name = item.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in names:
            raise ConfigError("Intent names must be unique snake_case")
        names.add(name)
        texts = item.get("examples")
        if not isinstance(texts, list) or len(texts) < 2 or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ConfigError(f"{name} needs at least two nonempty examples")
        for text in texts:
            key = text.casefold().strip()
            if key in examples:
                raise ConfigError(f"Duplicate example: {text}")
            examples.add(key)
        for field in ("requires", "blocks"):
            patterns = item.get(field, [])
            if not isinstance(patterns, list) or any(not isinstance(p, str) or not p for p in patterns):
                raise ConfigError(f"{name}.{field} must be a list of regex strings")
            for pattern in patterns:
                _compile(pattern)
        slots = item.get("slots", {})
        if not isinstance(slots, dict):
            raise ConfigError(f"{name}.slots must be an object")
        for slot, pattern in slots.items():
            if not isinstance(slot, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", slot) or not isinstance(pattern, str):
                raise ConfigError(f"Invalid slot in {name}")
            _compile(pattern)
    global_blocks = data.get("global_blocks", [])
    if not isinstance(global_blocks, list) or any(not isinstance(p, str) or not p for p in global_blocks):
        raise ConfigError("global_blocks must be a list of regex strings")
    for pattern in global_blocks:
        _compile(pattern)
    contrasts = data.get("contrasts", [])
    if not isinstance(contrasts, list):
        raise ConfigError("contrasts must be an array")
    for pair in contrasts:
        if not isinstance(pair, dict) or set(pair) != {"base", "variant", "expect"}:
            raise ConfigError("Each contrast needs base, variant and expect")
        if any(not isinstance(pair[k], str) or not pair[k].strip() for k in ("base", "variant")) or pair["expect"] not in {"same", "different", "variant_abstains"}:
            raise ConfigError("Invalid contrast")
    if set(data) - {"version", "thresholds", "intents", "global_blocks", "contrasts"}:
        raise ConfigError("Unknown config key")
    return data


def _compile(pattern: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern, re.IGNORECASE | re.UNICODE)
    except re.error as exc:
        raise ConfigError(f"Invalid regex {pattern!r}: {exc}") from exc


@dataclass
class Router:
    config: dict

    def __post_init__(self) -> None:
        self.rows = [(item["name"], example) for item in self.config["intents"] for example in item["examples"]]
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []
        self._fit(self.rows)

    def _fit(self, rows: list[tuple[str, str]]) -> None:
        counts = [features(text) for _, text in rows]
        df: Counter[str] = Counter()
        for one in counts:
            df.update(one.keys())
        n = len(rows)
        self.idf = {term: math.log((1 + n) / (1 + frequency)) + 1 for term, frequency in df.items()}
        self.vectors = [vector(one, self.idf) for one in counts]

    def route(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Request text must be nonempty")
        for pattern in self.config.get("global_blocks", []):
            if _compile(pattern).search(text):
                return {"status": "blocked", "intent": None, "reason": "global_block", "rule": pattern, "candidates": []}
        eligible = []
        for item in self.config["intents"]:
            if any(_compile(pattern).search(text) for pattern in item.get("blocks", [])):
                continue
            if item.get("requires") and not any(_compile(pattern).search(text) for pattern in item["requires"]):
                continue
            eligible.append(item["name"])
        if not eligible:
            return {"status": "review", "intent": None, "reason": "no_eligible_intent", "candidates": []}
        if len(eligible) > 1 and all(item.get("requires") for item in self.config["intents"] if item["name"] in eligible):
            return {"status": "review", "intent": None, "reason": "multiple_action_cues", "candidates": [{"intent": name} for name in eligible]}
        query = vector(features(text), self.idf)
        best: dict[str, tuple[float, str]] = defaultdict(lambda: (0.0, ""))
        for (name, example), row in zip(self.rows, self.vectors):
            score = similarity(query, row)
            if score > best[name][0]:
                best[name] = (score, example)
        ranking = sorted(((name, *best[name]) for name in eligible), key=lambda x: (-x[1], x[0]))
        candidates = [{"intent": name, "similarity": round(score, 4), "nearest_example": example} for name, score, example in ranking]
        top, score, _ = ranking[0]
        second = ranking[1][1] if len(ranking) > 1 else 0.0
        thresholds = self.config.get("thresholds", {})
        if score < thresholds.get("min_similarity", 0.3):
            return {"status": "review", "intent": None, "reason": "low_similarity", "candidates": candidates}
        if score - second < thresholds.get("min_margin", 0.05):
            return {"status": "review", "intent": None, "reason": "low_margin", "candidates": candidates}
        spec = next(item for item in self.config["intents"] if item["name"] == top)
        slots = {}
        for name, pattern in spec.get("slots", {}).items():
            matched = _compile(pattern).search(text)
            if not matched:
                return {"status": "review", "intent": None, "reason": f"missing_slot:{name}", "candidates": candidates}
            slots[name] = matched.group("value") if "value" in matched.groupdict() else matched.group()
        return {"status": "routed", "intent": top, "reason": "model_and_rules", "slots": slots, "candidates": candidates}

    def audit(self) -> dict:
        # Leave-one-out prevents the exact training example matching itself.
        examples = []
        for i, (expected, text) in enumerate(self.rows):
            held_out = Router(self.config)
            held_out.rows = self.rows[:i] + self.rows[i + 1 :]
            held_out._fit(held_out.rows)
            result = held_out.route(text)
            examples.append({"text": text, "expected": expected, "actual": result["intent"], "status": result["status"], "pass": result["status"] == "routed" and result["intent"] == expected})
        pairs = []
        for pair in self.config.get("contrasts", []):
            base = self.route(pair["base"])
            variant = self.route(pair["variant"])
            relation = pair["expect"]
            passed = (base["status"] == "routed" and (
                (relation == "same" and variant["status"] == "routed" and base["intent"] == variant["intent"])
                or (relation == "different" and variant["status"] == "routed" and base["intent"] != variant["intent"])
                or (relation == "variant_abstains" and variant["status"] != "routed")
            ))
            pairs.append({**pair, "base_result": base["intent"], "variant_result": variant["intent"], "variant_status": variant["status"], "pass": passed})
        return {"examples": examples, "contrasts": pairs, "example_passed": sum(x["pass"] for x in examples), "contrast_passed": sum(x["pass"] for x in pairs), "passed": all(x["pass"] for x in examples + pairs)}
