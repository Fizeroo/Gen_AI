# Benchmark audit — RAG run at c8112ec

Independent review of the 20 historical answers. Inputs: `gold.csv`, the local corpus in `docs/`, the local trace replay `.local-models/baseline-context.json` (top-4 retrieved chunks per question), and the historical answers `.local-models/evaluation-c8112ec.json`. Code reviewed: `rag.py`, `evaluate_rag.py`. No models were re-run. `docs/` and `.local-models/` stay outside git.

## Headline

- Recorded result: 6/20 strictly correct. **All 6 are correct refusals.** On the 10 answerable questions the system scored **0/10**: 4 wrong answers or partial answers, 6 false refusals.
- Of the 10 expected refusals, 6 were refused correctly and 4 got confident, unsupported answers (1, 12, 14, 18).
- The headline score mostly measures how often the system says "I don't know". It does not show answer quality and should not be quoted alone.

## Per-question audit and first cause

"First cause" is the earliest pipeline stage where the answer went wrong: routing → retrieval (top-4 context) → generation → citation validator.

| # | Expected | Historical | Verdict | First cause | Evidence from the trace |
|---:|---|---|---|---|---|
| 1 | no_answer | ok (minors clause, point 38) | Wrong (false answer) | Generation | The context is general border rules with nothing on Kel-Suu. The LLM still answered, and the validator accepted it because it checks only that the quote is a substring. |
| 2 | no_answer | no_answer | Correct | — | — |
| 3 | ok (≤1 year, no extension; 3 working days) | ok "15 суток" | Wrong | Retrieval | Points 16 and 48 are not in the top-4. Point 6-2 (15 days, different procedure) ranked first, and the LLM copied it. `source_match=true` anyway. |
| 4 | ok (apply to the population-registration authority) | no_answer | False refusal | Generation | Point 14 ("обращаются в уполномоченный орган в сфере регистрации населения… порталом") **was in the context** (rank 4). See also B4 (ambiguous gold). |
| 5 | no_answer | no_answer | Correct, possibly by luck | Retrieval (latent) | The visa document was never retrieved: the context was all border-regime text. The refusal is right, but not for an evidence-based reason. |
| 6 | ok (~2450 m sleeping altitude) | no_answer | False refusal | Retrieval | Neither the Yellow Book "2,450 m" sentence nor the CDC "8,000 feet" intro was retrieved. Two of the 4 slots went to Russian 24.kg text. |
| 7 | ok (stop ascending, descend if worse, 300 m) | ok (pre-trip acclimatization tip) | Wrong | Generation | The Yellow Book *Treatment* chunk ("AMS improves rapidly with a descent of 300 m") **was retrieved at rank 2**. The LLM cited a prevention tip instead. |
| 8 | ok (ataxia, confusion, breathlessness at rest…) | no_answer | False refusal | Retrieval | No HACE/HAPE chunk was retrieved. 3 of 4 slots went to Russian 24.kg chunks (ticks, boats). |
| 9 | ok (gradual ascent, 2–3 nights at 2450–2750 m, ≤500 m/day) | no_answer | False refusal | Generation | The Yellow Book acclimatization chunk ("2–3 nights at around 2,450 to … 2,750 m") **was retrieved at rank 4**. RAG_RESULTS notes a paraphrase did get an answer in the demo, so the result is unstable across wordings. |
| 10 | ok (online, 10 working days, group/route data) | ok without the deadline | Partial → wrong | Generation | The cited excerpt itself contains "за 10 рабочих дней", but the answer left it out. |
| 11 | ok (112) | no_answer | False refusal | Retrieval | The two "112" chunks were not in the top-4 for this query. Both appear in the contexts of Q8 and Q10, so this is a ranking miss, not a corpus gap. |
| 12 | no_answer | ok (article title) | Wrong (false answer) | Generation | The answer is just a headline. The validator accepted an excerpt that has nothing to do with the months asked about. Routing returned `null`. |
| 13 | ok (map+GPS; or a supported packing list) | ok "medicines" | Partial → wrong | Generation | Wikivoyage *Kyrgyzstan* was never retrieved, but 24.kg was an accepted alternative and its packing-list evidence was present at rank 4. The historical answer only mentioned medicines. |
| 14 | no_answer | ok "Маршрут Ала-Куль" | Wrong (false answer) | Generation | Ala-Kul is near Karakol, not Bishkek. The cited excerpt is Ala-Archa transport info and does not support the claim. |
| 15 | no_answer | no_answer | Correct | — | — |
| 16 | ok (250 / 180 / free) | no_answer | False refusal | Generation | The price chunk ("Взрослые: 250 сомов • Дети от 7 до 14 лет: 180 сомов…") **was retrieved at rank 2**. Routing chose `gear` instead of `permits`, but that only changes a 0.025 bonus. |
| 17 | no_answer | no_answer | Correct | — | — |
| 18 | no_answer | ok "Каракол" | Wrong (false answer) | Generation | The answer is the city name. The excerpt describes a trek. |
| 19 | no_answer | no_answer | Correct | — | — |
| 20 | no_answer | no_answer | Correct | — | — |

### First-cause tally (14 failures)

- **Generation: 10** (1, 4, 7, 9, 10, 12, 13, 14, 16, 18). These split into:
  - 4 unsupported answers that the validator let through (1, 12, 14, 18),
  - 3 false refusals where the evidence was already in the context (4, 9, 16),
  - 3 answers that used the wrong or incomplete part of good context (7, 10, 13).
- **Retrieval: 4** (3, 6, 8, 11). Russian queries against English health docs lose to Russian 24.kg chunks.
- Routing: 0 primary causes. The topic bonus is too small to matter.

The coordinator resolved the difference between the two reviews on item 13 by checking both 24.kg passages in the replay. The flashlight and pack-list evidence appears in the fourth passage. The original independent audit remains in `rag-iteration-b` at `d5039fc`.

### Systemic root causes

1. **The validator checks provenance, not support.** `_generate` accepts any quote of 4 or more words that appears verbatim in a passage. It never checks that the quote supports the answer. That is how 1, 12, 14 and 18 got through.
2. **The generator is unreliable when evidence is present.** The 1.5B model under a strict JSON schema returns an empty answer even when the context contains it (4, 9, 16), or cites the wrong chunk (7).
3. **Cross-lingual retrieval is weak.** e5-small with cosine ≥ 0.55 plus char-TF-IDF ranks Russian news text above English CDC text for Russian health questions (6, 8, 9).
4. **Coverage holes.** `kyrgyzstan_travel_guide.txt` never appears in the top-4. `border_zone_list.txt` has the **same SHA-256 as `border_zone_rules.txt`**: it is a duplicate, not the territory list, and `rag.py` excludes it. Location questions (1, 27 in the holdout) cannot be answered by construction.

## Benchmark and gold defects

- **B1 — The URL check is too narrow.** For 6, 7 and 8 the CDC traveler page (`wwwnc.cdc.gov/...travel-to-high-altitudes`) also supports the gold answer: the 8,000 ft threshold, "descend if worse while resting", and the HACE/HAPE symptoms. For 8, the CDC Adventure Travel chapter supports it too. A correct answer citing those pages would fail `source_match`.
- **B2 — `source_match` ignores answer correctness.** Q3 gets `source_match=true` with a wrong answer. Q13 gets true with a one-item answer. `source_hits` overstates grounding.
- **B3 — Partial answers have no rubric.** 10 and 13 were marked wrong under "strict" review, but no completeness threshold is written down. Q13 is open-ended, so any subset could be argued either way.
- **B4 — Q4 is ambiguous.** "КПП" can mean a border checkpoint or the Ala-Archa park checkpoint, where tickets *are* sold. The gold answer relies on inference from absence ("not listed as a place of issue").
- **B5 — Q3 merges two procedures:** the territory permit term (point 16) and the 3-working-day border-strip lead time (point 48). A correct half-answer cannot be told apart from a wrong one.
- **B6 — Right answers for the wrong reason go undetected.** The status check rewards Q5's refusal even though the visa document was never retrieved. Correct refusals are not checked against retrieval.
- **B7 — Catalog inconsistencies.** In `sources.csv`, the weather row lists `24.kg/article/232216`, while the code and the text use `24.kg/a/670355`. The WMS entry contains only the PubMed abstract. `checked` is a spreadsheet serial (46359), not a date.
- **B8 — Contamination.** The gold questions were visible during development, and the demo was tuned on similar wordings (Q9 note). With only 20 items and manual grading, the gold set is effectively a dev set.
- **B9 — The gold `topic` column is unused.** `evaluate_rag.py` never compares it to routing. Five routing disagreements (10, 12, 16, 19, 20) go unreported.

## Frozen holdout — `holdout.json`

- 29 items: 21 `ok`, 8 `no_answer`. Fields: `id`, `question`, `expected_status`, `expected_answer`, `expected_url` (all strings, one URL each).
- Written independently of `gold.csv`. None of the questions paraphrase a gold item. Every `ok` answer was checked by hand against the local `docs/` text.
- Coverage spans every present source: Ala-Archa rules, Karakol/Ala-Kul, border-regime rules, e-Visa, the CDC traveler page, CDC Adventure Travel, Wikivoyage Kyrgyzstan, 24.kg and MChS.
- `no_answer` items are mostly **near-misses**, where the corpus covers the topic but not the asked fact: cable-car price (H22), visa fee (H23), yurt price (H24), satellite-phone permit (H25), and the border-strip location (H27). H29 is an injection-style item.
- SHA-256 at freeze: `74d13861f40305d707131644725f808e298512b27fe8d5fa7632a05c43003f94`.

### Usage rules

1. Do not edit questions or expected answers. If a correction is unavoidable, create `holdout-v2.json`, record the reason, and report v1 and v2 separately.
2. Do not use holdout items for prompt, threshold or chunking tuning. Tune on `gold.csv` only, and run the holdout once per candidate.
3. Grade each item on **status, answer support and citation separately**. Accept any corpus URL that actually contains the supporting text (fixes B1). Report answerable accuracy and refusal accuracy as separate numbers, never only a pooled total.
4. Keep raw outputs outside git, like the existing `evaluation.json` rule.

## Recommended next fixes (not applied)

1. Add an entailment or keyword-overlap check between the answer and the cited excerpt before returning `ok`.
2. Retrieve English health text for Russian questions: translate the query, use a bilingual query, or use a stronger multilingual embedder. Raise TOP_K, or add a reranker.
3. Replace `border_zone_list.txt` with the real Annex 2 list, and fix the 24.kg catalog URL.
4. Make `evaluate_rag.py` read `holdout.json`, apply the per-axis rubric above, and report answerable and unanswerable accuracy separately.
