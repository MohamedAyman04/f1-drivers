# Milestone 3 — Parts 1 & 2: Intent Classification, Entity Extraction, Graph Retrieval & Podium Prediction

```bash
.venv/Scripts/python -m pip install -r m3/requirements.txt   # torch CPU wheel: --index-url https://download.pytorch.org/whl/cpu
python m3/entities.py        # Part 1: extractor self-checks
python m3/intents.py         # Part 1: rule-classifier self-checks
python m3/eval_intents.py    # Part 1: both classifiers on the labelled sets -> m3/eval/results/
python m3/retrieval.py       # Part 2: Neo4j graph retrieval & session cache self-checks
python m3/podium.py          # Part 2: saved Milestone 1 podium model + live SHAP/LIME self-checks
python m3/eval_retrieval.py  # Part 2: 60 QA items + M1->M2 integration + 8 podium cases -> m3/eval/results/
```

| File | What |
|---|---|
| `m3/intents.py` | label set + example phrasings, `RuleClassifier`, `EmbeddingClassifier`, `HybridClassifier`, `DEPLOYED` |
| `m3/entities.py` | gazetteer from `data/raw/*.csv`, `extract()`, `clarification()`, `resolve_choice()`, `merge()`, `mask()` |
| `m3/retrieval.py` | `INTENT_CATALOG`, 30 parameterised `CYPHER_TEMPLATES`, `GraphRetriever`, `filter_active_entities()`, `PipelineSession` |
| `m3/podium.py` | `PodiumPredictor` (loads `artifacts/m1_podium_bundle.joblib` & `artifacts/pre_race_features.csv`, live SHAP/LIME, pre-race KG Cypher context) |
| `m3/eval/intent_testset.csv` | 66 labelled questions (≥5 per intent, follow-ups, ambiguous names, OOS) |
| `m3/eval/intent_heldout.csv` | 22 more, written before the improvement round (generalisation check); two items later reworded to pass the near-copy check |
| `m3/eval/qa_testset.json` | 60 QA retrieval test items (44 core across all 10 intents, follow-ups, ambiguous surnames, empty results, OOS) |
| `m3/eval/podium_cases.json` | 8 podium prediction & explanation test cases (6 driver-and-race cases + 2 manual-input validation refusals) |
| `m3/eval/results/` | `intent_report.md` + 3 confusion PNGs; `retrieval_report.md` + `qualitative_sheet_40_items.csv` + `member2_eval_results.json` |

## API for the rest of the pipeline

```python
from m3.intents import DEPLOYED
from m3.entities import extract, clarification, resolve_choice, merge
from m3.retrieval import GraphRetriever, PipelineSession, filter_active_entities
from m3.podium import PodiumPredictor

# Option A: Stateful end-to-end session helper (Member 1 + Member 2 connected)
predictor = PodiumPredictor()                      # loads saved Milestone 1 bundle from artifacts/
session = PipelineSession(predictor=predictor)     # loads DEPLOYED() classifier + GraphRetriever()
turn = session.step(msg)                           # handles follow-ups, disambiguation replies, retrieval, and podium prediction

# Option B: Step-by-step call
clf = DEPLOYED()                                   # load once (embedding model ~90 MB, cached by HF)
retriever = GraphRetriever()
intent = clf.classify(msg, prev=cache_intent)      # Intent(label, status, scores, reason)
ex = extract(msg)                                  # Extraction(entities, ambiguous, spans)
entities = merge(cache_entities, ex.entities)      # follow-up: replace only the slots the message names
entities = filter_active_entities(intent.label, entities, ex, is_follow_up_turn=(intent.status == "follow_up"), text=msg)
ask = clarification(intent.label, ex, entities)    # str -> ask the user; None -> run the template
result = retriever.retrieve(intent.label, entities, question_text=msg, current_ex=ex, is_follow_up_turn=(intent.status == "follow_up"))
```

* `intent.status`: `ok`, `follow_up` (cached intent kept), `out_of_scope` (refuse, no trace), `clarify` (`label is None`: ask the user to rephrase).
* `entities`: `drivers`/`constructors`/`circuits` are lists of `{id, name}` with the graph's `driverId`/`constructorId`/`circuitId`; `grand_prix` is the race name exactly as in `Race.name`; `season` (int) or `season_range` ([from, to], inclusive). A race is `grand_prix` + `season`, or `circuit` + `season`. Prediction messages may also carry `grid`, `champ_pos`, `wins` and `points`; these belong to that message only and are never carried over by `merge`.
* **Cache contract (agreed design):** `merge` keeps every cached slot and replaces only the slots the new message names, as the brief requires (so "How many points did **he** score in 2019?" reuses the cached driver). The merged dict can therefore hold slots left over from an earlier question, for example a Silverstone circuit still cached when the user asks "How many times did Leclerc qualify on pole in 2022?". **Each template must read only the slots its intent needs** (the "Entities required" column below, plus that intent's optional filters) and must not filter on every non-empty slot.
* `ex.ambiguous` → `clarification()` lists the candidates; pass the user's reply to `resolve_choice(reply, candidates)`.

## Intents (10)

| Intent | Brief row | Entities required (else ask) | Example |
|---|---|---|---|
| driver_performance | Driver performance | driver | How many podiums did Leclerc get in 2022? |
| constructor_performance | Constructor performance | constructor | How reliable was Williams between 2014 and 2021? |
| head_to_head | Head-to-head | 2 drivers | Who finished ahead more often, Norris or Ricciardo at McLaren? |
| race_facts | Race and circuit facts | GP + year, or circuit | Who won the 2019 German Grand Prix? |
| qualifying_grid | Qualifying and grid | any of driver / team / circuit / race / season | Which driver gained the most places from the grid at Monza in 2021? |
| pit_stops | Pit stops and strategy | race, driver or season | What was the fastest pit stop at the 2023 Qatar Grand Prix? |
| season_history | Season and history | season or range | Which drivers changed teams between 2020 and 2021? |
| driver_profile | **extra type** | driver | Which teams has Fernando Alonso driven for? |
| podium_prediction | prediction path | driver | Predict Norris at the 2024 Miami Grand Prix |
| out_of_scope | refusal | — | What is Hamilton's salary? |

`driver_profile` (nationality, birth date, number, code, teams driven for, debut) is answerable from `Driver` properties plus `Result-[:FOR_CONSTRUCTOR]->Constructor`. **Refused (out of scope):** anything outside F1, and F1 topics with no data in the graph: salaries and contracts, tyres, weather, sprint races, lap times and lap records, penalties and safety cars, car technology, drivers' personal lives.

## The two classifiers

**Rule-based.** Weighted regexes per intent (keywords plus paraphrase families such as "fare against", "finished higher", "took victory", "dropped … spots"), plus entity-count cues: two drivers push toward head_to_head; a team and no driver push toward constructor_performance. A tie or no keyword means it asks the user to rephrase.

**Embedding similarity.** `sentence-transformers/all-MiniLM-L6-v2` (22M parameters, 384-dimensional, CPU, no API key). It's trained for sentence similarity, so it suits short paraphrased questions. The 96 example phrasings are embedded once at start-up. A message goes to the intent of its nearest example by cosine similarity. If the best score is below **0.45**, or within **0.03** of the second-best intent, it asks the user to rephrase. Both thresholds were fixed before evaluation; the sweep in the report is a sensitivity check, not tuning. Names and years are **masked** before embedding ("how many wins did *driver* have at *circuit* in *year*"), so similarity reflects the question's shape rather than who it's about.

**Shared rules (identical in both classifiers):**
- **Follow-ups.** If, after masking, a message has nothing left but filler ("And in 2020?", "What about Norris?", "2021?"), it names no new intent, so the cached one is kept. This is the *only* follow-up rule; a new question that merely lacks a rule keyword is not treated as a follow-up (the hybrid then asks the embedding classifier).
- **Out of scope.** Decided only by rules: either no F1 entity or term at all, or an explicit topic the graph has no data for. **Similarity alone never marks a message out of scope.** When the nearest example is OOS but no rule confirms it, the classifier asks the user to rephrase.

## Results and the deployed classifier

| Classifier | Test (66) first run | Test final | Rephrase rate | Held-out (22) first run | Held-out final |
|---|---|---|---|---|---|
| rule-based | 71.2% | 97.0% | 1.5% | 59.1% | 68.2% |
| embedding (masked) | 74.2% | 81.8% | 9.1% | 63.6% | 63.6% |
| **hybrid: rules, embedding fallback** | — | **98.5%** | 0.0% | — | **77.3%** |

"First run" held-out numbers are on the set before two items were reworded (see the review note below). Confusion matrices: `m3/eval/results/confusion_*.png`. Ablation: the embedding classifier **without masking** scores 59.1% on the first run and 66.7% on the final run, against 74.2% and 81.8% with masking.

**Deployed: the hybrid.** Rules decide when they match; the embedding classifier only handles messages the rules can't decide.
- The test-set figures for the rules are optimistic, because the improvement round added paraphrase patterns for the families that failed there. The held-out set is the honest comparison: rules 68.2%, embedding 63.6%, hybrid 77.3%.
- Rules are precise when they match. Their errors are mostly "no keyword", which is exactly where the embedding classifier generalises, so the fallback recovers those without adding wrong labels.
- Most of the embedding classifier's own errors are the margin rule asking to rephrase between related intents (driver_performance vs head_to_head, pit_stops vs driver_performance). The sweep shows margin 0 would reach 87.9%, but the margin is a required safety check, so it stays.
- Both parts are local and deterministic: no API key, no network after the first model download, milliseconds per message.

## Improvements made (before → after)

1. **Masking entities before embedding:** 59.1% → 74.2% (first run). Without it, "Hamilton" pulled questions toward whichever examples mentioned Hamilton.
2. **Out-of-scope decided by rules in a shared gate.** The first embedding run sent "What's Lewis Hamilton's favourite food?" to driver_profile and "safety car in the 2016 Brazilian GP" to race_facts. The fix makes an explicit unanswerable topic decide out of scope for both classifiers, and also adds other sports (Tour de France) to the non-F1 list.
3. **Paraphrase families in the rules** ("against / fare / finished higher", "dependable / retire", "started first / starting slot / climber", "topped the table", "represent", "going to … podium", "forecast / estimate / the model"). Prediction cues also got a higher weight, because future tense has to beat the fact keywords it appears with ("podium at the … GP"). Rules: 71.2% → 97.0% on the test set and 59.1% → 68.2% on the held-out set.
4. **Entity disambiguation without guessing.** A name shared by several drivers is narrowed only by facts in the message: the season ("Schumacher in 2021" → Mick) and a team ("Verstappen at Red Bull" → Max). If several candidates remain, the user is asked ("Schumacher" → Michael, Ralf or Mick; "Hamilton" with no season → Lewis or Duncan).

### Review corrections (after the first commit)

A review against the brief found these mistakes, now fixed:

- **Test leakage into the classifier examples.** The improvement round had added 15 embedding examples modelled on test-set failures, two of them near-verbatim ("Who started first at the … GP?"). That breaks the brief's rule that test questions are phrased differently from the examples and inflated the embedding score. All 15 were removed (embedding test 84.8% → 81.8%, hybrid held-out 81.8% → 77.3%). The eval script now *enforces* the rule: a test question whose masked word set overlaps an example of the same intent by ≥ 70% (Jaccard) fails the run. It caught one example mirroring the brief's follow-up "How many points did he score in 2019?" (example reworded) and two held-out items (reworded).
- **Guessing on shared surnames.** A "5× more race entries" rule picked Lewis over Duncan Hamilton automatically. The brief says to ask, so the rule was removed.
- **Inconsistent follow-ups.** The rule classifier also kept the cached intent when a *new* question had no keyword; the embedding classifier did not. That rule hid new questions and blocked the hybrid's fallback. Follow-ups are now decided only by the shared gate.
- **Stale cache slots.** `merge` carried a `grid: 1` from "qualify on pole" into a later prediction form, and kept an old circuit after a new Grand Prix was named. Pre-race fields are now per message, and Grand Prix / circuit are one venue slot.
- Word ordinals ("starting fourth") are now read as a grid slot; dead out-of-scope scoring code and a misleading comment were removed.

Honesty note: I read the held-out errors after the first improvement round. The prediction-weight change in (3) fixed a test-set error that has the same root cause as one held-out item, so that held-out item isn't fully independent.

## Entity extraction details

- **Sources:** gazetteers come from `drivers/constructors/circuits/races/results.csv`, the same rows the Milestone-2 graph was loaded from, so the ids match the graph. Text is normalised: lowercase, accents stripped ("Perez" = Pérez, "Raikkonen" = Räikkönen), and "GP" read as "Grand Prix". Matching takes the longest span first, so "Red Bull Ring" isn't read as Red Bull and "Mick Schumacher" isn't read as an ambiguous "Schumacher".
- **Aliases:**
  - Drivers: full name, surname, driverRef.
  - Constructors: name, ref, compact form ("redbull", "astonmartin") and a short sponsor list ("mercedes amg", "merc", "kick sauber", "vcarb").
  - Circuits: name, ref, city/location, name without generic words ("Yas Marina"), and country.
  - Races: Grand Prix name, plus "US GP" etc.
- **Surname vs team:** a surname that is also a team name means the team ("McLaren", "Williams"). Surnames that are ordinary English words ("Speed", "March", "Lewis" → Jackie Lewis) are never matched alone.
- **Seasons:** "in 2019", "between 2014 and 2021", "2014-2021", "from … to", "before 2020" → [1950, 2019], "after / since / until", "the 2010s".
- **Missing entities:** each intent has a required-slot check, and a failure gives a specific question ("Which year's German Grand Prix?", "Which two drivers should I compare?").

## Remaining limitations

- The held-out set still fails on two out-of-scope questions that use F1-sounding words but no listed topic ("Who will **win** the next election?", "How much **fuel** does an F1 car carry?"). The generic words "win" and "F1" count as F1 signal, and no rule names elections or fuel. An LLM check or a larger OOS example bank would be needed to catch these without hurting in-domain recall.
- The rules are a hand-maintained list. New phrasings ("top step", "stronger") fall through to the embedding classifier, which often asks to rephrase instead of answering. Rules can also be misled by a strong keyword in the wrong family: "**Number** of Grand Prix victories for Rosberg" goes to driver_profile (car *number*), "Which **country** is Magnussen from?" goes to race_facts (circuit location).
- Four aliases name both a driver and a circuit ("Villeneuve", "Gilles Villeneuve", "Rodriguez", "Galvez"); they are read as the driver. "Circuit Gilles Villeneuve" in full still matches the circuit.
- Strict disambiguation means "Hamilton" or "Verstappen" without a season or team always triggers a question.
- A follow-up that only names one driver replaces the whole driver list. In a head-to-head, "What about Bottas?" therefore leaves one driver, and the user gets asked for the second.
- There's no fuzzy matching for typos ("Verstapen") and no relative time ("last season").

---

# Milestone 3 — Part 3 (Member 3): LLM layer, model comparison, evaluation

```bash
# API key: free Groq key (console.groq.com, as in Labs 7-9). Never committed:
echo "GROQ_API_KEY=gsk_..." > llm_keys.txt      # gitignored; or: export GROQ_API_KEY=...
python m3/llm.py                                # self-checks (prompt sections, fallback on a dead endpoint)
python m3/eval_llm.py check                     # metric self-checks
python m3/eval_llm.py contexts                  # Neo4j + saved M1 model -> freeze rows/podium contexts (llm_contexts.json)
python m3/eval_llm.py run --version v1          # baseline: 3 models x {zero,few}-shot x 50 items (cached, resumable)
python m3/eval_llm.py run --version v2          # improved prompt, same rows
python m3/eval_llm.py report                    # llm_report.md, llm_metrics.json, llm_grading_sheet_40.csv (also printed)
```

| File | What |
|---|---|
| `m3/llm.py` | Persona/Context/Task grounded prompt (v1 baseline, v2 improved), few-shot blocks, `call_llm` (stdlib HTTP, OpenAI-compatible: Groq / OpenRouter / Ollama), `fallback_reading`, `explain_podium`, `answer_turn`, `chat_turn` (side-by-side models + logging) |
| `m3/eval_llm.py` | frozen contexts, runner, the six metrics, report, 40-item grading sheet |
| `m3/eval/results/llm_contexts.json` | the 50 frozen contexts: every model sees exactly the same rows |
| `m3/eval/results/llm_answers.json` | every answer + its prompt, keyed `version\|shot\|model\|item` (`v2a` = first v2 few-shot attempt, kept) |
| `m3/eval/results/llm_report.md` / `llm_metrics.json` | metric tables, zero vs few, before/after, error analysis |
| `m3/eval/results/llm_grading_sheet_40.csv` | 10 intents x 4 questions x 3 models; Rater 1 / Rater 2 fluency (1-5) and causal flag columns left blank for hand scoring |
| `m3/logs/turns.jsonl` | turn log (gitignored) |

## API for the Streamlit app (Member 4)

```python
from m3.llm import MODELS, chat_turn
turn = chat_turn(session, message, [model_a, model_b], few_shot=True)   # session = PipelineSession(predictor=...)
for a in turn["answers"]:      # one column per model
    a["model"], a["answer"], a["error"]   # error is None or exactly "API connection error"; answer then = direct reading of the rows
```
`turn` also keeps everything `PipelineSession.step` returns (intent, entities, retrieval trace, podium result). Clarifying questions and out-of-scope refusals are fixed text (no LLM call). Each model's answer is logged as one JSON line with message, intent, entities, template, Cypher, params, retrieved rows, prompt, answer, model, latency and input/output tokens.

## Prompt design
- **Persona:** "PitWall", an F1 data analyst who may only state facts from the retrieved rows.
- **Context:** question, detected intent, extracted entities, the session cache on follow-up turns, template id, the rows (max 10), and a fixed data-scope note (1950-2024 GP races; no sprints, laps, tyres, weather, penalties, salaries; pit stops from 2011, Q1-Q3 from 1994). Empty / out-of-scope contexts say so explicitly.
- **Task:** use only the context, quote numbers and names exactly, say when there is no data, state the scope, add no count or name.
- **Few-shot:** three worked answers (a real Vettel-2013 row from the same template, an empty result, an out-of-scope refusal), none of them in the test sets. Podium: one worked explanation with a fictional "Driver X".
- **Podium explanations** reuse Member 2's prompt (feature values, live SHAP/LIME, global SHAP, pre-race KG facts); v2 adds a contribution table.

## Models
Three families and sizes on Groq's free tier: `openai/gpt-oss-20b` (OpenAI, 20B MoE, reasoning hidden), `qwen/qwen3.8-27b` (Alibaba, 27B, reasoning off), `allam-2-7b` (SDAIA, 7B). Temperature 0. (`llama-3.1-8b-instant` was the planned Meta model but is not offered to this key.)

## Metrics (automatic, per answer)
- **Correctness:** share of gold values quoted. Gold = named columns of the rows the template returned at evaluation time (`KEY_COLUMNS`); numbers may be rounded or shown as % (0.8313 -> 83.1%).
- **Faithfulness:** no number and no driver/constructor name (found with Member 1's `extract`) that is absent from the context. Counts must match exactly; decimals may be rounded/truncated.
- **Out-of-scope refusal:** OOS + empty-result items whose answer says there is no data and adds nothing.
- **Explanation fidelity:** podium explanation names both top-2 |SHAP| features, uses no causal phrasing ("due to", "led to", "ensures", ...), and has no unsupported number.
- **Latency / tokens:** from the API `usage` field; rate-limit waits excluded.

Calibration: the deterministic fallback reading scores 1.0 on all four quality metrics, so a score below 1 is the model, not the checker. While reading the first results, five checker false positives were fixed before any comparison (curly apostrophes in refusals, list numbering, number words, unicode minus, "will finish" counted as causal).

## Results (50 items: 40-item sheet + 4 empty + 4 follow-up + 2 extra podium cases)

| prompt | shot | model | correctness | faithfulness | OOS refusal | expl. fidelity | latency s | in tok | out tok |
|---|---|---|---|---|---|---|---|---|---|
| v1 | zero | gpt-oss-20b | 0.972 | 0.98 | 1.0 | 1.0 | 0.67 | 654 | 148 |
| v1 | zero | qwen3.8-27b | 0.963 | 1.0 | 1.0 | 1.0 | 0.94 | 660 | 87 |
| v1 | zero | allam-2-7b | 0.796 | 0.68 | 1.0 | 0.0 | 0.59 | 736 | 181 |
| v1 | few | gpt-oss-20b | 1.0 | 1.0 | 1.0 | 1.0 | 5.95* | 975 | 138 |
| v1 | few | qwen3.8-27b | 0.969 | 1.0 | 1.0 | 1.0 | 6.50* | 1026 | 85 |
| v1 | few | allam-2-7b | 0.538 | 0.60 | 0.75 | 0.0 | 9.63* | 1154 | 185 |
| v2 | zero | gpt-oss-20b | 0.968 | 1.0 | 1.0 | 0.833 | 0.87 | 723 | 143 |
| v2 | zero | qwen3.8-27b | 0.969 | 1.0 | 1.0 | 1.0 | 1.09 | 725 | 95 |
| v2 | zero | allam-2-7b | 0.772 | 0.74 | 0.75 | 0.667 | 0.70 | 793 | 124 |
| v2 | few | allam-2-7b | 0.399 | 0.44 | 0.625 | 0.0 | 1.26 | 1210 | 143 |
| v2a | few | gpt-oss-20b | 0.964 | 1.0 | 1.0 | 1.0 | | | |
| v2a | few | qwen3.8-27b | 0.972 | 1.0 | 1.0 | 1.0 | | | |

\* v1 few-shot latencies were measured during a network outage (SSL drops, retried); v2 latencies (~1 s) are the representative ones. Full table, including the final v2 few-shot rows for gpt-oss/qwen, in `m3/eval/results/llm_report.md`.

**Zero-shot vs few-shot.** For the two larger models few-shot changes little (gpt-oss correctness 0.972 -> 1.0 on v1; qwen 0.963 -> 0.969) and costs ~+50% input tokens. For the 7B model few-shot *hurts* everything (v1 correctness 0.796 -> 0.538, faithfulness 0.68 -> 0.60, refusal 1.0 -> 0.75): it copies the examples' numbers and layout (e.g. "the 35% threshold" from the worked podium example) instead of reading the rows. Deploy few-shot only for the larger models.

**Before/after.** Weakest v1 metric: **explanation fidelity** (mean 0.667 over the six configs; allam 0.0, mostly SHAP values converted into wrong percentages, plus causal wording under few-shot). Improvement (v2): (1) context formatting — a ranked *contribution table* in plain-language feature names with percentage points already computed (SHAP x 100, signed) and the top two marked "MUST MENTION"; rows shown as `Row n: Field = value` instead of JSON; (2) stricter grounding rules — start with the answer, copy every number/name/year, compute nothing new, say which part is missing. Result: explanation fidelity mean 0.667 -> 0.750; allam zero-shot 0.0 -> 0.667, allam causal-free (few) 0.167 -> 1.0, top-2 features named (few) 0.5 -> 0.917; allam zero-shot faithfulness 0.68 -> 0.74. Trade-off: allam's zero-shot OOS refusal dropped 1.0 -> 0.75 and gpt-oss zero-shot fidelity 1.0 -> 0.833 (one explanation named only one of the top two features). The first v2 few-shot attempt (`v2a`) still showed the QA example rows in the old JSON layout; re-rendering them in the v2 row layout lifted allam few-shot faithfulness 0.34 -> 0.44 and refusal 0.375 -> 0.625, still below its zero-shot scores.

**Error analysis (LLM stage).** gpt-oss and qwen: no hallucinated values; misses are omissions (e.g. listing six transferred drivers without the count "6") and paraphrase ("Australia" for nationality "Australian"). allam-2-7b: hallucination from memory (Verstappen and Pérez "in the 2018 season", Alonso "born June 30, 1981", Carlos Sainz placed on the 2023 Monaco podium), misread rows (head-to-head "wins" taken from the Ahead column), preambles restating the instructions, and invented derived numbers in podium explanations. Upstream issues seen in the contexts: pit-stop `Longest/Avg_Stop_Seconds` include red-flag stoppages (2,483 s), so averages are inflated (Member 2 template).

## Remaining limitations (LLM layer)
- Groq free tier: 200k tokens/day per model; a full 300-call run uses ~200k per model, so a second full run the same day waits for the refill (`eval_llm.py run` honours `retry-after` and resumes from cache).
- Automatic metrics are string/number matching: a correct paraphrase ("Australia") or a correct but unrequested extra figure can be scored down; a wrong claim with no number or F1 name (e.g. "he dominated") is not caught. The 40-item hand-graded sheet covers fluency and causal language.
- The 7B model is not reliable for grounded answers even with v2; use gpt-oss-20b or qwen3.8-27b in the chat.
