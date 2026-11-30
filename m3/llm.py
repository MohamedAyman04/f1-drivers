"""Milestone 3, Member 3: LLM layer (Section 3).

Grounded-answer prompt (Persona / Context / Task), zero- vs few-shot, multi-model calls,
"API connection error" fallback to a direct reading of the retrieved rows, and turn logging.

Models are ids of the form ``provider/model``. Every provider speaks the OpenAI
chat-completions API, so one stdlib HTTP call covers all of them (no SDK needed):

    groq/openai/gpt-oss-20b           needs GROQ_API_KEY (free tier at console.groq.com, as in Labs 7-9)
    openrouter/<vendor>/<model>       needs OPENROUTER_API_KEY
    ollama/qwen3.5:4b                 local Ollama, no key

Keys come from environment variables, else from the untracked ``llm_keys.txt`` at the repo
root (KEY=VALUE lines, gitignored). Nothing is hardcoded.

    from m3.llm import MODELS, chat_turn
    turn = chat_turn(session, "Who won the 2019 German Grand Prix?", MODELS[:2])
    turn["answers"]  # one dict per model: model, answer, error ("API connection error" or None), latency_s, tokens
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from .retrieval import EMPTY_RESULT_MESSAGE, OUT_OF_SCOPE_MESSAGE, RetrievalResult
except ImportError:
    from retrieval import EMPTY_RESULT_MESSAGE, OUT_OF_SCOPE_MESSAGE, RetrievalResult  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
KEYS_FILE = ROOT / "llm_keys.txt"
LOG_FILE = Path(__file__).resolve().parent / "logs" / "turns.jsonl"
API_ERROR = "API connection error"

PROVIDERS = {  # provider -> (base url, key name or None)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": (os.environ.get("OLLAMA_URL", "http://localhost:11434/v1"), None),
}

# The compared models: three families (OpenAI, Alibaba, SDAIA) and three sizes (20B MoE, 27B, 7B).
MODELS = ["groq/openai/gpt-oss-20b", "groq/qwen/qwen3.8-27b", "groq/allam-2-7b"]

# Reasoning models answer directly: hidden/minimal reasoning, as in Lab 7 (gpt-oss) and Lab 9 (qwen).
EXTRA_BODY = {
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "reasoning_format": "hidden"},
    "qwen/qwen3.8-27b": {"reasoning_effort": "none"},
    "qwen3.5:4b": {"reasoning_effort": "none"},
}

MAX_ROWS = 10  # templates already LIMIT; this keeps the prompt small for list templates
RETRIES = 6    # free tiers answer 429 over the per-minute token budget, and connections drop: wait and retry
MAX_WAIT = 60  # longest rate-limit wait honoured per retry; the chat stays responsive, eval_llm raises it


# ---------------------------------------------------------------------------
# API keys and the model call
# ---------------------------------------------------------------------------

def get_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    if KEYS_FILE.is_file():
        for line in KEYS_FILE.read_text(encoding="utf-8-sig").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name and v.strip():
                return v.strip()
    return None


def call_llm(model_id: str, system: str, user: str, max_tokens: int = 400, timeout: float = 30) -> dict[str, Any]:
    """One chat completion. Raises on any failure (missing key, network, HTTP, bad payload).

    Latency is the successful request only (rate-limit waits are excluded).
    """
    provider, _, model = model_id.partition("/")
    base, key_name = PROVIDERS[provider]
    headers = {"Content-Type": "application/json", "User-Agent": "f1-graph-rag/1.0"}
    if key_name:
        key = get_key(key_name)
        if not key:
            raise RuntimeError(f"{key_name} not set")
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": max_tokens,
        **EXTRA_BODY.get(model, {}),
    }
    req = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(), headers)
    for attempt in range(RETRIES + 1):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or attempt == RETRIES:
                raise
            time.sleep(min(float(e.headers.get("retry-after") or 2 ** attempt), MAX_WAIT) + 0.5)
        except (urllib.error.URLError, ConnectionError, TimeoutError):  # dropped connection / SSL EOF
            if attempt == RETRIES:
                raise
            time.sleep(2 ** attempt)
    latency = time.perf_counter() - t0
    text = (data["choices"][0]["message"].get("content") or "").strip()
    if not text:
        raise RuntimeError("empty completion")
    usage = data.get("usage") or {}
    return {
        "text": text,
        "latency_s": round(latency, 3),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
    }


# ---------------------------------------------------------------------------
# Grounded-answer prompt (Persona / Context / Task)
# ---------------------------------------------------------------------------

PERSONA = (
    "You are PitWall, a Formula 1 data analyst for a Graph-RAG assistant. You turn rows retrieved "
    "from a Formula 1 knowledge graph (Grand Prix races 1950-2024) into short, conversational, "
    "precise answers for fans. You never use your own memory of Formula 1: the retrieved rows are "
    "the only source of facts you may state."
)

SCOPE_NOTE = (
    "The knowledge graph covers World Championship Grand Prix races 1950-2024: results, qualifying, "
    "pit stops, drivers, constructors, circuits and seasons. It excludes sprint races, lap times, "
    "tyres, weather, penalties, salaries and anything outside Formula 1. Pit-stop data exists "
    "only from 2011 and qualifying sessions (Q1/Q2/Q3) only from 1994."
)

TASK_V1 = """Answer the user's question using ONLY the CONTEXT above.
- Quote every number and name exactly as it appears in the retrieved results.
- If the results are empty or do not answer the question, say that the knowledge graph has no data for it (or that the context is insufficient) and stop. Do not fill the gap from your own knowledge.
- State the scope of the figures: what the numbers cover (season, period, circuit, race) and what they exclude.
- Do not add a count, a name, or a fact that is not in the context.
- Be conversational but precise: 1-4 sentences."""

# v2: the targeted improvement written after the v1 run. Weakest v1 metric = explanation fidelity (0.667 mean,
# allam-2-7b 0.0), driven by unsupported numbers; the same habit hurt allam's QA faithfulness (preambles that
# restate the task, facts from memory, computed totals). See m3/eval/results/llm_report.md.
TASK_V2 = """Answer the user's question using ONLY the CONTEXT above.
- Start directly with the answer. Do not restate these instructions or describe what you are about to do.
- Copy every number, name and year from the retrieved results or the extracted entities, exactly as written. Do not compute new numbers (no sums, differences, averages or rankings that are not in the results), and do not mention any year, driver, team or race that is not in the context.
- Read the row fields carefully: each "Row" is one record and each "Field = value" belongs to that record only.
- If the results are empty, say that the knowledge graph has no data for this question and stop. If the results do not contain part of what was asked, say that this part is not in the data. Never answer from your own knowledge.
- In one short sentence, state the scope of the figures: what they cover (season, period, circuit, race) and what they exclude.
- Be conversational but precise: 1-4 sentences, plain text."""


def _fmt_rows(rows: list[dict[str, Any]]) -> str:
    shown = rows[:MAX_ROWS]
    lines = [json.dumps(r, ensure_ascii=False, default=str) for r in shown]
    if len(rows) > len(shown):
        lines.append(f"(+{len(rows) - len(shown)} more rows not shown)")
    return "\n".join(lines)


def _fmt_entities(entities: dict[str, Any]) -> str:
    out = {}
    for k, v in (entities or {}).items():
        if isinstance(v, list):
            v = [e.get("name", e) if isinstance(e, dict) else e for e in v]
        if v not in (None, [], ""):
            out[k] = v
    return json.dumps(out, ensure_ascii=False, default=str)


def _fmt_rows_v2(rows: list[dict[str, Any]]) -> str:
    shown = rows[:MAX_ROWS]
    lines = [f"Row {n}: " + "; ".join(f"{k} = {', '.join(map(str, v)) if isinstance(v, list) else v}" for k, v in r.items())
             for n, r in enumerate(shown, 1)]
    if len(rows) > len(shown):
        lines.append(f"(+{len(rows) - len(shown)} more rows not shown)")
    return "\n".join(lines)


def build_context(question: str, intent: str, entities: dict[str, Any], result: RetrievalResult | None,
                  cache: dict[str, Any] | None = None, follow_up: bool = False, version: str = "v2") -> str:
    lines = [f"User question: {question}", f"Detected intent: {intent}", f"Extracted entities: {_fmt_entities(entities)}"]
    if follow_up and cache:
        lines.append(f"Follow-up turn: entities not named in this message were reused from the session cache {_fmt_entities(cache)}")
    if intent == "out_of_scope":
        lines.append("Retrieved results: NONE. The question is outside what the knowledge graph covers; no query was run.")
    elif result is None or result.is_empty:
        lines.append(f"Template: {getattr(result, 'template_id', 'none')}")
        lines.append("Retrieved results: NONE (the query returned 0 rows).")
    else:
        lines.append(f"Template: {result.template_id}")
        fmt = _fmt_rows_v2 if version == "v2" else _fmt_rows
        lines.append(f"Retrieved results ({len(result.rows)} rows):\n{fmt(result.rows)}")
    lines.append(f"Data scope: {SCOPE_NOTE}")
    return "\n".join(lines)


# Worked examples. Their rows are real outputs of the Member 2 templates for questions that
# are NOT in the evaluation sets (so few-shot cannot leak gold answers).
FEW_SHOT_QA = """Example 1
User question: How many wins did Sebastian Vettel get in 2013?
Detected intent: driver_performance
Retrieved results (1 rows):
{EX1_ROWS}
Answer: {EX1_ANSWER}

Example 2
User question: How many points did Lando Norris score in 1990?
Detected intent: driver_performance
Retrieved results: NONE (the query returned 0 rows).
Answer: The knowledge graph has no data for Lando Norris in 1990, so I can't give a points total for that season.

Example 3
User question: What's the weather forecast for the next Monaco Grand Prix?
Detected intent: out_of_scope
Retrieved results: NONE. The question is outside what the knowledge graph covers; no query was run.
Answer: I don't have the knowledge to answer that: the knowledge graph covers Grand Prix results, qualifying and pit stops from 1950-2024, and it has no weather data."""

FEW_SHOT_FILLS = {  # verbatim output of driver_season_or_career_stats (Vettel, 2013) on the live graph
    "EX1_ROWS": '{"Driver": "Sebastian Vettel", "First_Season": 2013, "Last_Season": 2013, "Entries": 19, "Starts": 19, "Points": 397.0, "Wins": 13, "Podiums": 16, "Points_Finishes": 18, "Retirements": 1, "Best_Finish": 1, "Avg_Finish": 2.63}',
    "EX1_ANSWER": "Sebastian Vettel won 13 of his 19 starts in 2013, adding 16 podiums and 397.0 points. These figures cover Grand Prix races of the 2013 season only; sprint races are not included.",
}


def few_shot_block(version: str = "v2") -> str:
    fills = dict(FEW_SHOT_FILLS)
    if version == "v2":  # same row format as the v2 context, so the example does not teach a different layout
        fills["EX1_ROWS"] = _fmt_rows_v2([json.loads(fills["EX1_ROWS"])])
    text = FEW_SHOT_QA
    for k, v in fills.items():
        text = text.replace("{" + k + "}", v)
    return text


def build_prompt(context: str, few_shot: bool = False, version: str = "v2") -> dict[str, str]:
    task = TASK_V2 if version == "v2" else TASK_V1
    user = f"CONTEXT:\n{context}\n\nTASK:\n{task}"
    if few_shot:
        user = f"WORKED EXAMPLES (format only; their facts are NOT context for this question):\n{few_shot_block(version)}\n\n{user}"
    return {"system": PERSONA, "user": user, "full_prompt": f"PERSONA:\n{PERSONA}\n\n{user}"}


# ---------------------------------------------------------------------------
# Fallback: direct reading of the retrieved results (no LLM)
# ---------------------------------------------------------------------------

def fallback_reading(intent: str, result: RetrievalResult | None) -> str:
    if intent == "out_of_scope":
        return OUT_OF_SCOPE_MESSAGE
    if result is None or result.is_empty or not result.rows:
        return (result.message if result and result.message else None) or EMPTY_RESULT_MESSAGE
    rows = result.rows[:MAX_ROWS]
    lines = [f"From the knowledge graph ({len(result.rows)} result row{'s' * (len(result.rows) != 1)}):"]
    for r in rows:
        lines.append("- " + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in r.items()))
    if len(result.rows) > len(rows):
        lines.append(f"(+{len(result.rows) - len(rows)} more rows)")
    return "\n".join(lines)


def generate(model_id: str, prompt: dict[str, str], fallback: str, max_tokens: int = 400) -> dict[str, Any]:
    """Call one model; on any failure return the fallback text and only 'API connection error'."""
    try:
        out = call_llm(model_id, prompt["system"], prompt["user"], max_tokens=max_tokens)
        return {"model": model_id, "answer": out["text"], "error": None, **{k: out[k] for k in ("latency_s", "input_tokens", "output_tokens")}}
    except Exception:  # noqa: BLE001 - the brief: a failed call surfaces only "API connection error"
        return {"model": model_id, "answer": fallback, "error": API_ERROR, "latency_s": None, "input_tokens": None, "output_tokens": None}


# ---------------------------------------------------------------------------
# Podium explanation (prompt built by Member 2's PodiumPredictor.build_explanation_prompt)
# ---------------------------------------------------------------------------

FEW_SHOT_PODIUM = (
    "WORKED EXAMPLE (format only; its numbers are NOT context for this prediction):\n"
    "The model gives Driver X a 62.0% chance of a podium, above its 35.0% threshold, so it predicts a podium. "
    "Starting from P2 on the grid is the feature the model leans on most here (about +30 percentage points); "
    "being 4th in the championship also pushes the estimate up a little (+5 points), while having no wins yet "
    "this season pulls it down slightly (-2 points). This matches the Milestone 1 finding that grid position is "
    "the model's most important input. Before this race, the knowledge graph shows Driver X with 3 starts and 1 "
    "podium at this circuit. These numbers describe what the model relies on, not what makes a driver finish on the podium."
)


FEATURE_NAMES = {
    "grid": "starting grid position",
    "drv_pos": "championship position before the race",
    "drv_pts_share": "share of the championship leader's points before the race",
    "drv_wins": "wins so far this season before the race",
}

FEW_SHOT_PODIUM_V2 = (
    "WORKED EXAMPLE (format only; its driver and numbers are NOT context for this prediction):\n"
    "Contribution table:\n"
    "1. starting grid position = 2 -> pushes the probability UP by 30.1 percentage points [MUST MENTION]\n"
    "2. championship position before the race = 4 -> pushes the probability UP by 5.2 percentage points [MUST MENTION]\n"
    "3. wins so far this season before the race = 0 -> pushes the probability DOWN by 2.0 percentage points\n"
    "Answer: The model gives Driver X a 62.0% chance of a podium, above its 35.0% threshold, so it predicts a podium. "
    "The input it relies on most is the starting grid position of 2, which pushes the estimate up by 30.1 percentage points; "
    "the championship position of 4 adds 5.2 points, while having 0 wins so far this season pulls it down by 2.0 points. "
    "Starting position is also the model's most important input across Milestone 1. Before this race, the knowledge graph shows "
    "Driver X with 3 starts and 1 podium at this circuit. These numbers describe what the model relies on, not what makes a driver finish on the podium."
)

PODIUM_TASK_V2 = """Write 4-7 plain-text sentences for a Formula 1 fan:
1. Give the podium probability, the threshold and the predicted class, copied from the context.
2. Using the CONTRIBUTION TABLE, say which inputs push the probability up and which push it down, by how many percentage points. Mention every [MUST MENTION] feature by its plain-language name. Copy the percentage-point numbers from the table; do not compute any other number.
3. Mention the Milestone 1 global finding and the pre-race knowledge-graph facts, copying their numbers exactly.
4. Describe contributions only as what the model relies on or weighs. Never say a feature causes, leads to, results in, ensures or guarantees a podium, and never use "because of", "due to" or "thanks to".
5. Do not add any feature, value, count or fact that is not in the context."""


def contribution_table(shap: dict[str, float], values: dict[str, float]) -> str:
    ranked = sorted(shap, key=lambda f: abs(shap[f]), reverse=True)
    lines = []
    for n, f in enumerate(ranked, 1):
        v = values.get(f)
        v = f"{v:.3f}" if f == "drv_pts_share" and v is not None else (f"{v:g}" if v is not None else "n/a")
        direction = "UP" if shap[f] >= 0 else "DOWN"
        lines.append(f"{n}. {FEATURE_NAMES.get(f, f)} = {v} -> pushes the probability {direction} by "
                     f"{abs(shap[f]) * 100:.1f} percentage points" + (" [MUST MENTION]" if n <= 2 else ""))
    return "\n".join(lines)


def podium_prompt(pred: Any, few_shot: bool = False, version: str = "v2") -> dict[str, str]:
    p = pred.explanation_prompt  # {"persona", "context", "task", "full_prompt"} from Member 2
    if version == "v2":
        table = contribution_table(pred.shap_contributions, pred.feature_values)
        user = f"CONTEXT:\n{p['context']}\n\nCONTRIBUTION TABLE (live SHAP x 100, strongest first):\n{table}\n\nTASK:\n{PODIUM_TASK_V2}"
        example = FEW_SHOT_PODIUM_V2
    else:
        user = f"CONTEXT:\n{p['context']}\n\nTASK:\n{p['task']}\n7. Write 4-7 sentences for a fan; you may round SHAP values to percentage points."
        example = FEW_SHOT_PODIUM
    if few_shot:
        user = f"{example}\n\n{user}"
    return {"system": p["persona"], "user": user, "full_prompt": f"PERSONA:\n{p['persona']}\n\n{user}"}


def explain_podium(pred: Any, model_id: str, few_shot: bool = False, version: str = "v2") -> dict[str, Any]:
    prompt = podium_prompt(pred, few_shot, version)
    fallback = pred.grounded_explanation or pred.refusal_message or "No prediction available."
    if not pred.is_valid:
        return {"model": model_id, "answer": fallback, "error": None, "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0, "prompt": ""}
    return {**generate(model_id, prompt, fallback, max_tokens=600), "prompt": prompt["full_prompt"]}


# ---------------------------------------------------------------------------
# One chat turn: Member 1/2 pipeline -> one answer per model -> log
# ---------------------------------------------------------------------------

def answer_turn(turn: dict[str, Any], question: str, model_id: str, few_shot: bool = False,
                version: str = "v2", cache: dict[str, Any] | None = None) -> dict[str, Any]:
    """Grounded answer for one PipelineSession.step() output and one model."""
    intent = turn["intent"].label if turn.get("intent") is not None else None
    if turn.get("clarification") or intent == "out_of_scope":
        # Clarifying question or out-of-scope refusal: fixed text, no LLM call (nothing to ground, nothing to invent).
        # The evaluation still sends OOS contexts to every model to measure its refusal behaviour.
        text = turn.get("clarification") or OUT_OF_SCOPE_MESSAGE
        return {"model": model_id, "answer": text, "error": None, "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0, "prompt": ""}
    if intent == "podium_prediction" and turn.get("podium") is not None:
        return explain_podium(turn["podium"], model_id, few_shot, version)
    result = turn.get("retrieval")
    follow = getattr(turn.get("intent"), "status", "") == "follow_up"
    ctx = build_context(question, intent or "out_of_scope", turn.get("entities", {}), result, cache, follow, version)
    prompt = build_prompt(ctx, few_shot, version)
    return {**generate(model_id, prompt, fallback_reading(intent, result)), "prompt": prompt["full_prompt"]}


def log_turn(record: dict[str, Any], path: Path = LOG_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def chat_turn(session: Any, message: str, models: list[str], few_shot: bool = True, version: str = "v2") -> dict[str, Any]:
    """Run one user message through PipelineSession and answer with each model (side-by-side columns).

    Every model's answer is logged as one line of m3/logs/turns.jsonl with the message, intent,
    entities, template, Cypher, params, retrieved rows, prompt, answer, model, latency and tokens.
    """
    cache_before = dict(session.cache_entities)
    turn = session.step(message)
    res = turn.get("retrieval")
    answers = [answer_turn(turn, message, m, few_shot, version, cache_before) for m in models]
    intent = turn["intent"].label if turn.get("intent") is not None else None
    for a in answers:
        log_turn({
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "message": message,
            "status": turn.get("status"),
            "intent": intent,
            "entities": turn.get("entities"),
            "template": getattr(res, "template_id", None),
            "cypher": getattr(res, "cypher", None),
            "params": getattr(res, "params", None),
            "results": getattr(res, "rows", None),
            "prompt": a["prompt"],
            "answer": a["answer"],
            "error": a["error"],
            "model": a["model"],
            "few_shot": few_shot,
            "latency_s": a["latency_s"],
            "input_tokens": a["input_tokens"],
            "output_tokens": a["output_tokens"],
        })
    return {**turn, "answers": answers}


if __name__ == "__main__":
    # Self-checks that need no Neo4j and no model.
    empty = RetrievalResult("driver_performance", "t", "", {}, [], True, message=EMPTY_RESULT_MESSAGE)
    rows = RetrievalResult("race_facts", "t", "", {}, [{"Winner": "Max Verstappen", "Points": 25.0}], False)
    assert fallback_reading("out_of_scope", None) == OUT_OF_SCOPE_MESSAGE
    assert fallback_reading("driver_performance", empty) == EMPTY_RESULT_MESSAGE
    assert "Winner: Max Verstappen" in fallback_reading("race_facts", rows)
    p = build_prompt(build_context("Who won?", "race_facts", {"season": 2021}, rows), few_shot=True)
    assert "PERSONA" in p["full_prompt"] and "CONTEXT" in p["user"] and "TASK" in p["user"] and "Example 1" in p["user"]
    assert "{EX1" not in p["user"]
    PROVIDERS["dead"] = ("http://127.0.0.1:9", None)  # nothing listens on port 9: the call must fail
    bad = generate("dead/x", p, "FALLBACK")
    assert bad["answer"] == "FALLBACK" and bad["error"] == API_ERROR, bad
    print("llm.py: all checks passed")
