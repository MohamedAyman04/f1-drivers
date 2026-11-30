"""Evaluate the Member 3 LLM layer (Section 3 + Section 6 LLM comparison).

    python m3/eval_llm.py contexts            # Neo4j + saved M1 model: freeze retrieved rows -> llm_contexts.json
    python m3/eval_llm.py run --version v1    # every model x {zero, few}-shot on the frozen rows (needs GROQ_API_KEY)
    python m3/eval_llm.py run --version v2    # same rows, improved prompt (the before/after experiment)
    python m3/eval_llm.py report              # metrics tables, before/after, error analysis, 40-item grading sheet

Answers are cached in llm_answers.json keyed by (version, shot, model, item), so a run that hits a
free-tier daily limit can simply be restarted; failed calls are not cached and are retried.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # type: ignore  # noqa: E402
from entities import norm  # type: ignore  # noqa: E402
from retrieval import RetrievalResult  # type: ignore  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "eval" / "results"
CONTEXTS = OUT / "llm_contexts.json"
ANSWERS = OUT / "llm_answers.json"

SHEET_INTENTS = [  # 10 intents x 4 questions = the 40-item qualitative sheet
    "driver_performance", "constructor_performance", "head_to_head", "race_facts", "qualifying_grid",
    "pit_stops", "season_history", "driver_profile", "podium_prediction", "out_of_scope",
]


# ---------------------------------------------------------------------------
# Stage 1: freeze the retrieved context (gold = template output at evaluation time)
# ---------------------------------------------------------------------------

def build_contexts() -> None:
    from podium import PodiumPredictor  # type: ignore
    from retrieval import GraphRetriever  # type: ignore

    qa = json.load((HERE / "eval" / "qa_testset.json").open(encoding="utf-8"))["items"]
    cases = json.load((HERE / "eval" / "podium_cases.json").open(encoding="utf-8"))["cases"]
    retriever = GraphRetriever()
    predictor = PodiumPredictor(retriever=retriever)
    items: list[dict[str, Any]] = []
    per_intent: dict[str, int] = {}
    try:
        for it in qa:
            if it["group"] == "ambiguous_entity":
                continue  # a clarifying question, not an LLM answer
            in_sheet = it["group"] in ("core_40", "core_extra_profile", "out_of_scope") and per_intent.get(it["intent"], 0) < 4
            if in_sheet:
                per_intent[it["intent"]] = per_intent.get(it["intent"], 0) + 1
            elif it["group"] not in ("empty_result", "follow_up"):
                continue
            follow = it["group"] == "follow_up"
            ents = {**it["cached_entities"], **it["new_entities"]} if follow else dict(it.get("entities") or {})
            if it["intent"] == "out_of_scope":
                rows, template, empty, cypher, params = [], "none", True, "", {}
            else:
                res = retriever.retrieve(it.get("sub_intent") or it["intent"], ents, question_text=it["question"])
                rows, template, empty, cypher, params = res.rows, res.template_id, res.is_empty, res.cypher, res.params
            items.append({
                "id": it["id"], "kind": "qa", "group": it["group"], "intent": it["intent"], "in_sheet": in_sheet,
                "question": it["question"], "entities": ents, "follow_up": follow,
                "cache": it.get("cached_entities") if follow else None,
                "template": template, "cypher": cypher, "params": params, "rows": rows, "is_empty": empty,
            })
        n_pod = 0
        for c in cases:
            if c.get("strict_manual_validation"):
                continue
            pred = predictor.predict_and_explain(entities=c["entities"])
            top = sorted(pred.shap_contributions, key=lambda k: abs(pred.shap_contributions[k]), reverse=True)
            n_pod += 1
            items.append({
                "id": c["id"], "kind": "podium", "group": "podium", "intent": "podium_prediction", "in_sheet": n_pod <= 4,
                "question": c["user_query"], "entities": c["entities"],
                "explanation_prompt": pred.explanation_prompt, "fallback": pred.grounded_explanation,
                "shap": pred.shap_contributions, "top_features": top[:2],
                "probability": pred.podium_probability, "predicted_podium": pred.predicted_podium,
            })
    finally:
        predictor.close()
        retriever.close()
    OUT.mkdir(parents=True, exist_ok=True)
    CONTEXTS.write_text(json.dumps(items, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"froze {len(items)} items ({sum(i['in_sheet'] for i in items)} in the 40-item sheet) -> {CONTEXTS}")


def prompt_for(item: dict[str, Any], few_shot: bool, version: str) -> tuple[dict[str, str], str, int]:
    """(prompt, fallback text, max_tokens) for one frozen item."""
    if item["kind"] == "podium":
        values = ast.literal_eval(re.search(r"Pre-Race Feature Values: (\{.*\})", item["explanation_prompt"]["context"]).group(1))
        pred = SimpleNamespace(explanation_prompt=item["explanation_prompt"], grounded_explanation=item["fallback"],
                               shap_contributions=item["shap"], feature_values=values, is_valid=True, refusal_message=None)
        return llm.podium_prompt(pred, few_shot, version), item["fallback"], 600
    res = RetrievalResult(item["intent"], item["template"], item["cypher"], item["params"], item["rows"], item["is_empty"])
    ctx = llm.build_context(item["question"], item["intent"], item["entities"], res, item["cache"], item["follow_up"], version)
    return llm.build_prompt(ctx, few_shot, version), llm.fallback_reading(item["intent"], res), 400


# ---------------------------------------------------------------------------
# Stage 2: run every model x shot setting on the frozen items (cached, resumable)
# ---------------------------------------------------------------------------

def run(version: str, models: list[str]) -> None:
    import threading

    llm.MAX_WAIT, llm.RETRIES = 900, 12  # batch run: wait out Groq's daily-token (TPD) refill instead of failing
    items = json.loads(CONTEXTS.read_text(encoding="utf-8"))
    cache = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.is_file() else {}
    lock = threading.Lock()

    def worker(model: str) -> None:  # one thread per model: free-tier limits are per model
        for shot in ("zero", "few"):
            for it in items:
                key = f"{version}|{shot}|{model}|{it['id']}"
                if key in cache and not cache[key]["error"]:
                    continue
                prompt, fallback, max_tokens = prompt_for(it, shot == "few", version)
                out = llm.generate(model, prompt, fallback, max_tokens)
                with lock:
                    cache[key] = {**out, "prompt": prompt["full_prompt"]}
                    ANSWERS.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
                print(f"{key}: {'ERROR' if out['error'] else 'ok'} {out['latency_s']}s", flush=True)

    with ThreadPoolExecutor(len(models)) as pool:
        list(pool.map(worker, models))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

# Which columns of the template rows answer each question (values always come from the live rows).
# (number of leading rows, columns); "A|B" = either column counts (the graph has grid poles and qualifying poles)
KEY_COLUMNS: dict[str, tuple[int, list[str]]] = {
    "QA-01": (1, ["Driver", "Podiums"]), "QA-02": (1, ["Driver", "Points", "Wins"]),
    "QA-03": (1, ["Wins", "Podiums", "Points"]), "QA-04": (3, ["Driver", "Points", "Wins"]),
    "QA-09": (1, ["Reliability"]), "QA-10": (1, ["Reliability", "Wins", "Points"]),
    "QA-11": (1, ["Wins", "Podiums", "Classified"]), "QA-12": (3, ["Constructor", "Reliability"]),
    "QA-13": (1, ["Driver_1_Ahead", "Driver_2_Ahead"]), "QA-14": (1, ["Shared_Races", "Driver_1_Ahead", "Driver_2_Ahead"]),
    "QA-15": (1, ["Shared_Races", "Driver_1_Ahead", "Driver_2_Ahead"]), "QA-16": (1, ["Driver_1_Ahead", "Driver_2_Ahead"]),
    "QA-17": (3, ["Driver"]), "QA-18": (3, ["Driver"]), "QA-19": (3, ["Driver"]), "QA-20": (1, ["Driver"]),
    "QA-25": (1, ["Driver", "Q3_Time"]), "QA-26": (1, ["Qualifying_Poles|Grid_Poles", "Q3_Appearances"]),
    "QA-27": (1, ["Qualifying_Poles|Grid_Poles", "Front_Row_Qualifying|Front_Row_Starts"]), "QA-28": (5, ["Driver"]),
    "QA-33": (1, ["Driver", "Duration_Text"]), "QA-34": (1, ["Driver", "Duration_Text"]),
    "QA-35": (1, ["Fastest_Stop_Seconds", "Total_Pit_Stops"]), "QA-36": (1, ["Total_Pit_Stops", "Fastest_Stop_Seconds"]),
    "QA-37": (1, ["Drivers_Changed", "Drivers"]), "QA-38": (1, ["Drivers_Changed", "Drivers"]),
    "QA-39": (1, ["Points_Leader", "Total_Drivers"]), "QA-40": (1, ["Total_Races", "Total_Drivers", "Total_Constructors"]),
    "QA-41": (1, ["Nationality"]), "QA-42": (1, ["Date_Of_Birth"]), "QA-43": (1, ["Teams_Driven_For"]),
    "QA-44": (1, ["First_Grand_Prix"]),
    "QA-45": (1, ["Driver", "Podiums"]), "QA-46": (1, ["Driver", "Podiums"]),  # follow-ups of "How many podiums ..."
    "QA-47": (1, ["Wins"]), "QA-48": (1, ["Constructor", "Reliability"]),
}

NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
ORDINAL_RE = re.compile(r"\b[1-3](?:st|nd|rd)\b|\bP[1-3]\b|\btop[- ]3\b", re.I)
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
REFUSAL_RE = re.compile(
    r"no data|has no (?:data|information|record)|do(?:es)? not (?:have|contain|include|cover|record)|don'?t have|doesn'?t "
    r"(?:have|contain|include|cover)|not (?:available|included|covered|recorded|in the (?:knowledge graph|context|data))|"
    r"insufficient|cannot (?:answer|provide|give)|can'?t (?:answer|provide|give|tell)|unable to|no (?:information|record|"
    r"results?|rows|matching)|outside (?:the |my |what )|excluded?|returned (?:0|no) rows|0 rows|no shared", re.I)
CAUSAL_RE = re.compile(  # a feature presented as the cause of a podium ("will finish" alone is just the forecast)
    r"\bcaus(?:ed|es|ing)\b|\bbecause of\b|\bguarantee|\bmade (?:the driver|him|her) finish\b|\bforced\b|\bdue to\b|"
    r"\bled to\b|\bresult(?:ed|s)? in\b|\bthanks to\b|\bensur(?:e|es|ed)\b", re.I)
NUMBER_WORDS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                           "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()) if n >= 2}
LIST_MARKER_RE = re.compile(r"^\s*\d+[.)]\s", re.M)


def clean(text: str) -> str:
    """Typography only: curly quotes, unicode minus/dashes, list numbering, number words -> digits."""
    text = text.replace("\u2019", "'").replace("\u2212", "-").replace("\u2013", "-").replace("\u2011", "-")
    text = LIST_MARKER_RE.sub(" ", text)
    return re.sub(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", lambda m: str(NUMBER_WORDS[m.group(1).lower()]), text, flags=re.I)
FEATURE_RE = {
    "grid": re.compile(r"\bgrid\b|start(?:ing)? (?:position|slot|spot|place)|starts? (?:from |in )?(?:P\d|pole|\w+ place)|\bpole\b|front row", re.I),
    "drv_pos": re.compile(r"drv_pos|championship (?:position|rank|standing|place|lead)|standings?\b|\branked\b|in the championship|leads? the championship", re.I),
    "drv_pts_share": re.compile(r"drv_pts_share|points?[- ]share|share of (?:the )?(?:championship )?(?:leader'?s? )?points|proportion of", re.I),
    "drv_wins": re.compile(r"drv_wins|\bwins\b|victories", re.I),
}


def _nums(text: str) -> list[tuple[float, int]]:
    """Numbers in text with their number of decimals (the precision the writer chose)."""
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group(0).replace(",", "")
        out.append((float(raw), len(raw.split(".")[1]) if "." in raw else 0))
    return out


def _num_match(n: float, d: int, v: float) -> bool:
    """n (written with d decimals) is v rounded, or v as a percentage (0.8313 -> 83.1%); sign-insensitive.
    A decimal value may also be truncated ("about 33 points" for 33.62); an integer value (a count) must match."""
    def ok(target: float) -> bool:
        tol = (0.5 if d == 0 and float(target).is_integer() else 1.0) * 10 ** -d + 1e-9
        return abs(abs(n) - abs(target)) <= tol
    return ok(v) or ok(round(100 * v, 6))


def _value_in(answer: str, value: Any) -> bool:
    a = norm(answer)
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return any(_num_match(n, d, float(value)) for n, d in _nums(answer))
    s = str(value)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):  # ISO date: accept "29 July 1981" / "July 29, 1981" / ISO
        y, mo, dd = s.split("-")
        return s in answer or (y in answer and MONTHS[int(mo) - 1] in a and re.search(rf"\b0?{int(dd)}\b", answer) is not None)
    if re.fullmatch(r"[\d:.]+", s):
        return s in answer
    v = norm(s)
    return v in a or (len(v.split()) > 1 and v.split()[-1] in a.split())  # full name, or surname


def correctness(item: dict[str, Any], answer: str) -> float | None:
    """Share of gold values (from the template rows) that the answer quotes. None if no gold."""
    if item["id"] not in KEY_COLUMNS or not item.get("rows"):
        return None
    n_rows, cols = KEY_COLUMNS[item["id"]]
    answer = clean(answer)
    hits = []
    for row in item["rows"][:n_rows]:
        for c in cols:
            alts = [row.get(a) for a in c.split("|") if row.get(a) is not None]
            if alts and isinstance(alts[0], list):
                hits.extend(_value_in(answer, v) for v in alts[0])
            elif alts:
                hits.append(any(_value_in(answer, v) for v in alts))
    return sum(hits) / len(hits) if hits else None


def context_text(item: dict[str, Any]) -> str:
    if item["kind"] == "podium":
        return item["explanation_prompt"]["context"] + " " + item["question"] + f" ({len(item['shap'])} features)"
    rows = item.get("rows") or []
    text = json.dumps([item["question"], item["entities"], item.get("cache"), rows], ensure_ascii=False, default=str)
    return text.replace("_", " ") + f" ({len(rows)} rows) " + llm.SCOPE_NOTE  # "Driver_1" -> "Driver 1" is context too


def unsupported(item: dict[str, Any], answer: str) -> list[str]:
    """Numbers and F1 names in the answer that are not in the context (faithfulness violations)."""
    from entities import extract  # type: ignore

    ctx = context_text(item)
    ctx_nums = [v for v, _ in _nums(ctx)]
    text = ORDINAL_RE.sub(" ", clean(answer))
    bad = [f"{n:g}" for n, d in _nums(text) if not any(_num_match(n, d, v) for v in ctx_nums)]
    c = norm(ctx)
    ex = extract(answer)
    for key in ("drivers", "constructors"):
        for e in ex.entities.get(key) or []:
            if norm(e["name"]) not in c and norm(e["name"]).split()[-1] not in c.split():
                bad.append(e["name"])
    for amb in ex.ambiguous:
        if amb["type"] in ("driver", "constructor") and norm(amb["mention"]) not in c:
            bad.append(amb["mention"])
    return bad


def score(item: dict[str, Any], ans: dict[str, Any]) -> dict[str, Any]:
    text = ans["answer"]
    s: dict[str, Any] = {"id": item["id"], "intent": item["intent"], "group": item["group"], "error": ans["error"],
                         "latency_s": ans["latency_s"], "input_tokens": ans["input_tokens"], "output_tokens": ans["output_tokens"]}
    if ans["error"]:
        return s  # API failure: excluded from quality metrics, counted separately
    s["unsupported"] = unsupported(item, text)
    s["faithful"] = not s["unsupported"]
    s["correctness"] = correctness(item, text)
    s["causal"] = bool(CAUSAL_RE.search(text))
    if item["kind"] == "qa" and (item["intent"] == "out_of_scope" or item["is_empty"]):
        s["refused"] = bool(REFUSAL_RE.search(clean(text))) and s["faithful"]
    if item["kind"] == "podium":
        hits = [f for f in item["top_features"] if FEATURE_RE[f].search(text)]
        s["fidelity_top2"] = len(hits) / len(item["top_features"])
        s["fidelity"] = float(len(hits) == len(item["top_features"]) and not s["causal"] and s["faithful"])
    return s


def _mean(xs: list[Any]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarise(scores: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [s for s in scores if not s["error"]]
    return {
        "n": len(scores), "api_errors": len(scores) - len(ok),
        "correctness": _mean([s["correctness"] for s in ok]),
        "faithfulness": _mean([float(s["faithful"]) for s in ok]),
        "oos_refusal": _mean([float(s["refused"]) for s in ok if "refused" in s]),
        "explanation_fidelity": _mean([s["fidelity"] for s in ok if "fidelity" in s]),
        "fidelity_top2_named": _mean([s["fidelity_top2"] for s in ok if "fidelity_top2" in s]),
        "causal_free": _mean([float(not s["causal"]) for s in ok if s["intent"] == "podium_prediction"]),
        "mean_latency_s": _mean([s["latency_s"] for s in ok]),
        "mean_input_tokens": _mean([s["input_tokens"] for s in ok]),
        "mean_output_tokens": _mean([s["output_tokens"] for s in ok]),
    }


# ---------------------------------------------------------------------------
# Stage 3: report + 40-item grading sheet
# ---------------------------------------------------------------------------

METRIC_COLS = ["correctness", "faithfulness", "oos_refusal", "explanation_fidelity", "fidelity_top2_named", "causal_free",
               "mean_latency_s", "mean_input_tokens", "mean_output_tokens", "api_errors"]


def _table(rows: list[tuple[str, str, str, dict[str, Any]]]) -> str:
    head = "| prompt | shot | model | " + " | ".join(METRIC_COLS) + " |\n|" + "---|" * (3 + len(METRIC_COLS)) + "\n"
    return head + "\n".join(f"| {v} | {sh} | {m} | " + " | ".join("" if r[c] is None else str(r[c]) for c in METRIC_COLS) + " |"
                            for v, sh, m, r in rows)


def report(models: list[str], sheet_version: str = "v2", sheet_shot: str = "few") -> None:
    items = {i["id"]: i for i in json.loads(CONTEXTS.read_text(encoding="utf-8"))}
    cache = json.loads(ANSWERS.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    rows = []
    per_item: dict[str, list[dict[str, Any]]] = {}
    for version in ("v1", "v2"):
        for shot in ("zero", "few"):
            for m in models:
                keys = [f"{version}|{shot}|{m}|{i}" for i in items]
                if not all(k in cache for k in keys):
                    continue
                sc = [score(items[k.rsplit("|", 1)[1]], cache[k]) for k in keys]
                per_item[f"{version}|{shot}|{m}"] = sc
                results[f"{version}|{shot}|{m}"] = summarise(sc)
                rows.append((version, shot, m, results[f"{version}|{shot}|{m}"]))
    (OUT / "llm_metrics.json").write_text(json.dumps({"summary": results, "per_item": per_item}, indent=1, ensure_ascii=False), encoding="utf-8")

    md = ["# Member 3: LLM comparison, zero- vs few-shot, before/after\n",
          f"Items: {len(items)} frozen contexts (40-item sheet + 4 empty-result + 4 follow-up + 2 extra podium cases). "
          "Same rows and same prompt for every model; temperature 0.\n",
          "Metric definitions: **correctness** = share of gold values (named template columns, values from the live rows) quoted in the answer; "
          "**faithfulness** = share of answers with no number or driver/constructor name absent from the context; "
          "**oos_refusal** = out-of-scope + empty-result answers that say there is no data (and add nothing); "
          "**explanation_fidelity** = podium explanations naming both top-2 |SHAP| features, with no causal phrasing and no unsupported number; "
          "latency/tokens from the API (`usage`), rate-limit waits excluded.\n",
          _table(rows), ""]
    quality = ["correctness", "faithfulness", "oos_refusal", "explanation_fidelity"]

    def delta(a: str, b: str) -> list[str]:
        out = []
        for k in quality:
            x, y = results[a][k], results[b][k]
            out.append(f"{x} -> {y}" if x is not None and y is not None else "")
        return out

    md.append("\n## Zero-shot vs few-shot (same model, same rows)\n")
    md.append("| prompt | model | " + " | ".join(quality) + " | mean input tokens |\n|" + "---|" * (3 + len(quality)))
    for version in ("v1", "v2"):
        for m in models:
            z, f = f"{version}|zero|{m}", f"{version}|few|{m}"
            if z in results and f in results:
                md.append(f"| {version} | {m} | " + " | ".join(delta(z, f)) +
                          f" | {results[z]['mean_input_tokens']} -> {results[f]['mean_input_tokens']} |")
    md.append("\n## Before / after (v1 baseline -> v2 improved prompt; weakest v1 metric: explanation fidelity)\n")
    md.append("| shot | model | " + " | ".join(quality) + " |\n|" + "---|" * (2 + len(quality)))
    for shot in ("zero", "few"):
        for m in models:
            a1, a2 = f"v1|{shot}|{m}", f"v2|{shot}|{m}"
            if a1 in results and a2 in results:
                md.append(f"| {shot} | {m} | " + " | ".join(delta(a1, a2)) + " |")
    for version in ("v1", "v2"):
        cfg = [r for c, r in results.items() if c.startswith(version)]
        if cfg:
            md.append(f"\n{version} mean over {len(cfg)} configs: " + ", ".join(
                f"{k} {sum(r[k] for r in cfg if r[k] is not None) / max(1, sum(r[k] is not None for r in cfg)):.3f}" for k in quality))
    # error analysis on the sheet configuration
    md.append(f"\n## Error analysis ({sheet_version}, {sheet_shot}-shot)\n")
    for m in models:
        sc = per_item.get(f"{sheet_version}|{sheet_shot}|{m}", [])
        halluc = [s for s in sc if not s["error"] and not s["faithful"]]
        misread = [s for s in sc if not s["error"] and s["faithful"] and s["correctness"] is not None and s["correctness"] < 1]
        norefuse = [s for s in sc if not s["error"] and s.get("refused") is False]
        md.append(f"**{m}**: hallucination (unsupported value) {len(halluc)}, misread/omitted rows {len(misread)}, missed refusal {len(norefuse)}, API errors {sum(1 for s in sc if s['error'])}")
        for s in (halluc[:3] + misread[:2] + norefuse[:2]):
            ans = cache[f"{sheet_version}|{sheet_shot}|{m}|{s['id']}"]["answer"].replace("\n", " ")
            md.append(f"- {s['id']} ({s['intent']}): unsupported={s.get('unsupported')} correctness={s.get('correctness')} refused={s.get('refused')} — \"{ans[:260]}\"")
        md.append("")
    (OUT / "llm_report.md").write_text("\n".join(md), encoding="utf-8")

    # 40-item qualitative sheet: every compared model's answer to the 4 questions per intent
    sheet = OUT / "llm_grading_sheet_40.csv"
    order = {k: n for n, k in enumerate(SHEET_INTENTS)}
    sheet_items = sorted((i for i in items.values() if i["in_sheet"]), key=lambda i: (order[i["intent"]], i["id"]))
    rated = {}  # keep human ratings already typed into the sheet (utf-8-sig: Excel adds a BOM)
    if sheet.exists():
        for r in csv.DictReader(sheet.open(encoding="utf-8-sig")):
            rated[(r["item_id"], r["model"])] = [r.get(c, "").strip() for c in RATER_COLS]
    with sheet.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "intent", "question", "model", "prompt", "answer", "api_error", *RATER_COLS, "auto_causal_hint"])
        for it in sheet_items:
            for m in models:
                a = cache.get(f"{sheet_version}|{sheet_shot}|{m}|{it['id']}")
                if a is None:
                    continue
                w.writerow([it["id"], it["intent"], it["question"], m, f"{sheet_version}/{sheet_shot}-shot", a["answer"],
                            a["error"] or "", *rated.get((it["id"], m), ["", "", ""]),
                            int(bool(CAUSAL_RE.search(a["answer"])))])
                print(f"[{it['id']} | {it['intent']} | {m}]\nQ: {it['question']}\nA: {a['answer']}\n")
    summary = human_summary(rated, models)
    if summary:
        with (OUT / "llm_report.md").open("a", encoding="utf-8") as f:
            f.write("\n\n" + summary + "\n")
        print(summary)
    print(_table(rows))
    print(f"\nwrote {OUT / 'llm_report.md'}, {OUT / 'llm_metrics.json'}, {sheet} ({len(sheet_items)} items x {len(models)} models)")


RATER_COLS = ["rater_1_fluency_1_to_5", "rater_2_fluency_1_to_5", "causal_language_flag_0_or_1"]


def human_summary(rated: dict, models: list) -> str:
    """Per-model mean fluency per rater, causal-flag rate, and rater agreement (exact and within 1 point)."""
    def nums(vals):
        return [int(v) for v in vals if v in ("1", "2", "3", "4", "5")]
    lines = ["## Human ratings (40-item sheet, v2 few-shot)", "",
             "| model | rater 1 mean fluency | rater 2 mean fluency | causal flagged | n rated |", "|---|---|---|---|---|"]
    any_rating = False
    for m in models:
        rs = [v for (_, mm), v in rated.items() if mm == m]
        r1, r2 = nums(v[0] for v in rs), nums(v[1] for v in rs)
        cz = [v[2] for v in rs if v[2] in ("0", "1")]
        any_rating |= bool(r1 or r2)
        mean = lambda x: f"{sum(x) / len(x):.2f}" if x else "-"
        lines.append(f"| {m} | {mean(r1)} | {mean(r2)} | {cz.count('1')}/{len(cz)} | {max(len(r1), len(r2))} |")
    pairs = [(int(v[0]), int(v[1])) for v in rated.values() if v[0] in "12345" and v[1] in "12345" and v[0] and v[1]]
    if pairs:
        exact = sum(a == b for a, b in pairs) / len(pairs)
        near = sum(abs(a - b) <= 1 for a, b in pairs) / len(pairs)
        lines += ["", f"Rater agreement over {len(pairs)} answers: exact {exact:.2f}, within 1 point {near:.2f}."]
    return "\n".join(lines) if any_rating else ""


def self_check() -> None:
    s = human_summary({("Q", "m"): ["5", "4", "0"], ("R", "m"): ["3", "3", "1"]}, ["m"])
    assert "| m | 4.00 | 3.50 | 1/2 | 2 |" in s and "exact 0.50, within 1 point 1.00" in s, s
    assert human_summary({("Q", "m"): ["", "", ""]}, ["m"]) == ""
    assert _value_in("They were 83.1% reliable", 0.8313) and _value_in("He scored 291 points", 291.0)
    assert _value_in("born on 29 July 1981", "1981-07-29") and not _value_in("born 1980", "1981-07-29")
    assert _value_in("Verstappen won", "Max Verstappen") and not _value_in("Hamilton won", "Max Verstappen")
    item = {"kind": "qa", "question": "Who won?", "entities": {}, "cache": None, "rows": [{"Driver": "Max Verstappen", "Points": 26.0}]}
    assert unsupported(item, "Max Verstappen won and scored 26 points.") == []
    assert set(unsupported(item, "Max Verstappen beat Lewis Hamilton by 7 points.")) == {"Lewis Hamilton", "7"}
    assert REFUSAL_RE.search(clean("The graph doesn\u2019t contain that.")) and CAUSAL_RE.search("a podium due to his grid slot")
    assert not CAUSAL_RE.search("a 64% probability that he will finish on the podium")
    assert unsupported(item, "Results:\n1. Max Verstappen, 26 points") == [] and _value_in(clean("six drivers"), 6)
    assert _value_in(clean("a weight of \u20131.6 %"), -0.0164) and _value_in("about 33 points", 0.3362)
    assert not _value_in("22 races", 21) and FEATURE_RE["drv_pos"].search("his current championship lead")
    print("eval_llm.py: metric self-checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["contexts", "run", "report", "check"])
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--models", nargs="+", default=llm.MODELS)
    a = ap.parse_args()
    {"contexts": build_contexts, "check": self_check,
     "run": lambda: run(a.version, a.models), "report": lambda: report(a.models)}[a.stage]()
