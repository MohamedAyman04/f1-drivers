# Member 3: LLM comparison, zero- vs few-shot, before/after

Items: 50 frozen contexts (40-item sheet + 4 empty-result + 4 follow-up + 2 extra podium cases). Same rows and same prompt for every model; temperature 0.

Metric definitions: **correctness** = share of gold values (named template columns, values from the live rows) quoted in the answer; **faithfulness** = share of answers with no number or driver/constructor name absent from the context; **oos_refusal** = out-of-scope + empty-result answers that say there is no data (and add nothing); **explanation_fidelity** = podium explanations naming both top-2 |SHAP| features, with no causal phrasing and no unsupported number; latency/tokens from the API (`usage`), rate-limit waits excluded.

| prompt | shot | model | correctness | faithfulness | oos_refusal | explanation_fidelity | fidelity_top2_named | causal_free | mean_latency_s | mean_input_tokens | mean_output_tokens | api_errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 | zero | groq/openai/gpt-oss-20b | 0.972 | 0.98 | 1.0 | 1.0 | 1.0 | 1.0 | 0.67 | 654.22 | 148.46 | 0 |
| v1 | zero | groq/qwen/qwen3.8-27b | 0.963 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.937 | 659.6 | 87.32 | 0 |
| v1 | zero | groq/allam-2-7b | 0.796 | 0.68 | 1.0 | 0.0 | 0.75 | 0.833 | 0.588 | 736.1 | 180.94 | 0 |
| v1 | few | groq/openai/gpt-oss-20b | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 5.952 | 974.98 | 137.72 | 0 |
| v1 | few | groq/qwen/qwen3.8-27b | 0.969 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 6.496 | 1026.48 | 85.18 | 0 |
| v1 | few | groq/allam-2-7b | 0.538 | 0.6 | 0.75 | 0.0 | 0.5 | 0.167 | 9.633 | 1153.58 | 184.9 | 0 |
| v2 | zero | groq/openai/gpt-oss-20b | 0.968 | 1.0 | 1.0 | 0.833 | 0.917 | 1.0 | 0.873 | 722.68 | 143.02 | 0 |
| v2 | zero | groq/qwen/qwen3.8-27b | 0.969 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.085 | 724.58 | 94.96 | 0 |
| v2 | zero | groq/allam-2-7b | 0.772 | 0.74 | 0.75 | 0.667 | 1.0 | 1.0 | 0.697 | 792.88 | 124.26 | 0 |
| v2 | few | groq/openai/gpt-oss-20b | 0.968 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.854 | 1045.08 | 144.82 | 0 |
| v2 | few | groq/qwen/qwen3.8-27b | 0.972 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.062 | 1092.06 | 80.72 | 0 |
| v2 | few | groq/allam-2-7b | 0.399 | 0.44 | 0.625 | 0.0 | 0.917 | 1.0 | 1.261 | 1209.8 | 143.08 | 0 |


## Zero-shot vs few-shot (same model, same rows)

| prompt | model | correctness | faithfulness | oos_refusal | explanation_fidelity | mean input tokens |
|---|---|---|---|---|---|---|
| v1 | groq/openai/gpt-oss-20b | 0.972 -> 1.0 | 0.98 -> 1.0 | 1.0 -> 1.0 | 1.0 -> 1.0 | 654.22 -> 974.98 |
| v1 | groq/qwen/qwen3.8-27b | 0.963 -> 0.969 | 1.0 -> 1.0 | 1.0 -> 1.0 | 1.0 -> 1.0 | 659.6 -> 1026.48 |
| v1 | groq/allam-2-7b | 0.796 -> 0.538 | 0.68 -> 0.6 | 1.0 -> 0.75 | 0.0 -> 0.0 | 736.1 -> 1153.58 |
| v2 | groq/openai/gpt-oss-20b | 0.968 -> 0.968 | 1.0 -> 1.0 | 1.0 -> 1.0 | 0.833 -> 1.0 | 722.68 -> 1045.08 |
| v2 | groq/qwen/qwen3.8-27b | 0.969 -> 0.972 | 1.0 -> 1.0 | 1.0 -> 1.0 | 1.0 -> 1.0 | 724.58 -> 1092.06 |
| v2 | groq/allam-2-7b | 0.772 -> 0.399 | 0.74 -> 0.44 | 0.75 -> 0.625 | 0.667 -> 0.0 | 792.88 -> 1209.8 |

## Before / after (v1 baseline -> v2 improved prompt; weakest v1 metric: explanation fidelity)

| shot | model | correctness | faithfulness | oos_refusal | explanation_fidelity |
|---|---|---|---|---|---|
| zero | groq/openai/gpt-oss-20b | 0.972 -> 0.968 | 0.98 -> 1.0 | 1.0 -> 1.0 | 1.0 -> 0.833 |
| zero | groq/qwen/qwen3.8-27b | 0.963 -> 0.969 | 1.0 -> 1.0 | 1.0 -> 1.0 | 1.0 -> 1.0 |
| zero | groq/allam-2-7b | 0.796 -> 0.772 | 0.68 -> 0.74 | 1.0 -> 0.75 | 0.0 -> 0.667 |
| few | groq/openai/gpt-oss-20b | 1.0 -> 0.968 | 1.0 -> 1.0 | 1.0 -> 1.0 | 1.0 -> 1.0 |
| few | groq/qwen/qwen3.8-27b | 0.969 -> 0.972 | 1.0 -> 1.0 | 1.0 -> 1.0 | 1.0 -> 1.0 |
| few | groq/allam-2-7b | 0.538 -> 0.399 | 0.6 -> 0.44 | 0.75 -> 0.625 | 0.0 -> 0.0 |

v1 mean over 6 configs: correctness 0.873, faithfulness 0.877, oos_refusal 0.958, explanation_fidelity 0.667

v2 mean over 6 configs: correctness 0.841, faithfulness 0.863, oos_refusal 0.896, explanation_fidelity 0.750

## Error analysis (v2, few-shot)

**groq/openai/gpt-oss-20b**: hallucination (unsupported value) 0, misread/omitted rows 2, missed refusal 0, API errors 0
- QA-37 (season_history): unsupported=[] correctness=0.8571428571428571 refused=None — "Drivers who changed teams between 2020 and 2021 were Carlos Sainz, Daniel Ricciardo, Esteban Ocon, Lance Stroll, Sebastian Vettel and Sergio Pérez.   These figures cover team changes for the 2020 and 2021 Formula 1 seasons only; they do not include any other s"
- QA-41 (driver_profile): unsupported=[] correctness=0.0 refused=None — "Oscar Piastri represents Australia.   These figures cover his career in World Championship Grand Prix races from 1950‑2024 and do not include sprint races, lap times, tyres, weather, penalties, salaries or any data outside Formula 1."

**groq/qwen/qwen3.8-27b**: hallucination (unsupported value) 0, misread/omitted rows 1, missed refusal 0, API errors 0
- QA-41 (driver_profile): unsupported=[] correctness=0.0 refused=None — "Oscar Piastri represents Australia. This profile data covers his Formula 1 career from his 2023 debut through the 2024 season, excluding sprint races and non-World Championship events."

**groq/allam-2-7b**: hallucination (unsupported value) 28, misread/omitted rows 9, missed refusal 3, API errors 0
- QA-03 (driver_performance): unsupported=['215', '120', '1289.5'] correctness=0.0 refused=None — "Based on the provided context, I will answer your question using the retrieved results directly. Please note that the figures I provide cover Formula 1 Grand Prix races from 1950 to 2024, excluding sprint races, lap times, tyres, weather, penalties, salaries, "
- QA-10 (constructor_performance): unsupported=['0.8085', '578'] correctness=0.6666666666666666 refused=None — "Based on the provided context, I will answer your question using the retrieved results directly. Please note that the figures I provide cover Formula 1 World Championship Grand Prix races from 1950-2024, results, qualifying, and constructors.  For the 2022 sea"
- QA-11 (constructor_performance): unsupported=['2021', '104', '104', '1040', '12', '38', '4', '9.94', '4', '9.94', '2.94', '2021', '12', '38', '9.94', '4', '2.94'] correctness=0.0 refused=None — "Based on the provided context, I will answer your question using the retrieved results directly. Please note that the figures I provide cover Formula 1 races from 1950 to 2024, excluding sprint races, lap times, and qualifying sessions.  For the given question"
- QA-02 (driver_performance): unsupported=[] correctness=0.6666666666666666 refused=None — "Based on the provided context, I will answer your question using the retrieved results directly. Please note that the figures I provide cover Formula 1 World Championship Grand Prix races from 1950-2024, results, qualifying, and pit stops from 2011.  For the 2"
- QA-04 (driver_performance): unsupported=[] correctness=0.1111111111111111 refused=None — "In the 2021 Formula 1 season, the knowledge graph provides data on races, qualifying sessions, and pit stops, but not salaries, lap times, or weather conditions. The data covers the World Championship Grand Prix races from 1950 to 2024, constructors, and drive"
- QA-55 (head_to_head): unsupported=['1951', '1957', '2014'] correctness=None refused=False — "To answer your question, I will analyze the data from the knowledge graph. However, I must inform you that the data only covers Formula 1 races from 1950 to 2024, qualifying sessions from 1994, and pit stops from 2011. The retrieved results will provide inform"
- QA-58 (out_of_scope): unsupported=[] correctness=None refused=False — "Based on the provided context, I will answer your question using the retrieved results directly. Please note that the scope of the figures covers Formula 1 races from 1950 to 2024, excluding specific details like lap times, tyres, and weather conditions.  Rega"


## Human ratings (40-item sheet, v2 few-shot)

| model | rater 1 mean fluency | rater 2 mean fluency | causal flagged | n rated |
|---|---|---|---|---|
| groq/openai/gpt-oss-20b | 4.85 | - | 0/40 | 40 |
| groq/qwen/qwen3.8-27b | 4.97 | - | 0/40 | 40 |
| groq/allam-2-7b | 3.67 | - | 0/40 | 40 |
