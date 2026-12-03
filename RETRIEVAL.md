# Retrieval iteration A

`retrieval.rank(question, topic, chunks, scores) -> list[int]` is a drop-in replacement for the inline `sorted(...)[:TOP_K]` ranking in `rag.ask_docs`. `rag.py` is not changed. To wire it in later, replace that expression with `rank(question, topic, chunks, scores)`.

## Status of measurements

The coordinator subsequently ran the branch's comparison on the live E5 model. Both individual rankings found complete evidence in 4/10 cases, with different hits. See [release measurements](RAG_EVALUATION.md) for the integrated result.

**The new ranker has not been measured.** This session could not run Python or reach LM Studio, because every shell command needed approval and none was granted. The baseline numbers below come from reading the trace replay `.local-models/baseline-context.json` by hand. The comparison with the new ranker is reasoning only. To measure both rankers on the same embeddings, run:

```powershell
python retrieval_recall.py   # same LM_STUDIO_* variables as evaluate_rag.py
```

The script prints a hit or miss per case for `baseline` and `rank`, plus the totals. Only `gold.csv` is used. Per the audit rules, `holdout.json` should be run once per candidate and never used for tuning.

## Evidence recall@4 of the baseline (trace replay, 10 answerable cases)

A case counts as a hit when every required evidence fact is inside the top-4 chunks. The markers are listed in `retrieval_recall.py`.

| # | Needed evidence | In top-4? | Why missed |
|---|---|---|---|
| 3 | п.16 (≤1 year) + п.48 (3 working days) | miss | Same document, but other clauses (6-2, 9–11, the tail of 48) ranked higher |
| 4 | п.14/23 (registration authority) | hit (rank 4) | — |
| 6 | Yellow Book "sleeping altitude ≥2,450 m" | miss | 2 of 4 slots went to Russian 24.kg text |
| 7 | descent ≥300 m + "descent is mandatory" | partial | Treatment chunk present; the "worsen → mandatory" sentence is in the next chunk |
| 8 | HACE ataxia/confusion + HAPE dyspnea at rest | miss | 3 of 4 slots went to 24.kg (ticks, boats) |
| 9 | 2–3 nights at 2,450–2,750 m + ≤500 m/night | partial | Chunk cut at "before proceeding to"; the next overlapping chunk holds the full rule |
| 10 | "за 10 рабочих дней" | hit | — |
| 11 | "номеру 112" | miss | Both 112 chunks exist but ranked below the MChS registration and border chunks |
| 13 | map+GPS (Wikivoyage) or 24.kg list | hit via 24.kg | Wikivoyage *Kyrgyzstan* is in none of the 20 contexts |
| 16 | "Взрослые: 250 сомов" | hit | — |

Baseline: **4/10 full hits, 2 partial, 4 misses.** These failures match the audit's retrieval-first causes (3, 6, 8, 11, 13).

Diagnosis:
1. **Cross-lingual gap.** The health questions are in Russian and the evidence is in English. Character n-gram TF-IDF cannot bridge the two languages, and e5-small cosine prefers Russian 24.kg prose.
2. **Topic bonus too weak.** At 0.025, the bonus is invisible against the cosine spread. Health was routed correctly for 6, 8 and 9 and still lost.
3. **Score-scale mixing.** Cosine (a narrow ~0.7–0.9 band for e5) and TF-IDF are summed with fixed weights, so the lexical signal cannot lift exact-term matches such as "номер" → "номеру 112", or "срок/1 год".

## Alternatives compared (by reasoning against the evidence)

| Option | 3 | 6/8/9 | 11 | 13/16 | Verdict |
|---|---|---|---|---|---|
| Hard topic filter | ? | helps | ? | **breaks**: 16 routed `gear` (evidence in `permits`), 13 needs the `weather` doc | Rejected |
| Larger soft topic bonus only | no change | helps crowding; still picks health chunks by weak cosine | no change | neutral | Too weak alone |
| **RRF(dense, bilingual BM25) + soft topic bonus** | lexical "срок", "пропуск→разрешение", "рабоч" | glossary adds altitude/descent/symptoms/acclimatization terms; title "Горная болезнь…" also matches | "номер", "спасат" match the 112 chunk | Wikivoyage reachable via trek/map/gps terms | **Chosen** |

## Design of `retrieval.rank`

- **Eligibility:** cosine ≥ 0.55, the same abstain gate as `rag.MIN_SCORE`. Ranking never filters by topic.
- **Lexical signal:** BM25 (k1 = 1.5, b = 0.75) over `title + text`. Terms are prefix-stemmed to 5 characters, which handles Russian case endings and English *acclimatize/acclimatization*. The query is expanded with a small RU→EN **domain** glossary and a Cyrillic→Latin transliteration for place names (каракол → karakol). The tokenizer keeps the Kyrgyz letters ө, ү, ң, so «Ысык-Көл» stays one token instead of breaking into fragments. These letters do not appear in the current corpus or the gold set.
- **Fusion:** reciprocal-rank fusion `1/(10+rank_dense) + 1/(10+rank_bm25)`. It is scale-free, so there are no weights to calibrate between cosine and BM25. k = 10 suits a corpus of about 100 chunks.
- **Topic prior:** +0.03 for the routed topic. That is roughly 4–6 fused ranks, so it is a soft preference and never a filter.
- **Chunking unchanged.** The evidence does not require a change: every gold fact fits inside one 120-word window, and the 30-word overlap keeps the full rule for case 9 in a single chunk. The misses are ranking misses, not cut evidence.

Risks: the glossary was written while the gold questions were visible (audit B8), so improvements on `gold.csv` overstate the real gain. Judge the ranker on the holdout. The cosine gate still decides abstention; the new ranker only reorders eligible chunks. Better retrieval cannot fix generation-first failures (4, 7, 9, 10, 16 per the audit).

## Review: `.local-models/BENCHMARK_AUDIT.md`

I agree with the audit. Its retrieval-first set {3, 6, 8, 11, 13} matches my trace analysis, with one difference: for 13, the 24.kg packing chunk *was* in the top-4 at rank 4. Under the gold's "either source" rule, retrieval was sufficient for 13 and generation is the first cause. Wikivoyage *Kyrgyzstan* never ranking is still a real coverage gap. The audit's key point stands: 9 of 14 failures happen at generation, so retrieval alone can lift at most about 5 answerable cases.

## Review: `.local-models/generation.diff` (coordinator patch to `rag.py`)

1. **High — grounding removed.** Citations become passage IDs, and `excerpt` becomes the whole passage. The substring check, the only grounding guard, is deleted. Any non-empty answer with any valid ID now returns `ok`. The audit's top cause (1, 12, 14, 18: unsupported answers that got through) becomes easier to hit, not harder. Keep an answer-to-passage support check, such as key-term or number overlap between the answer and the cited passages, before returning `ok`.
2. **Medium — the failure class changes.** An out-of-range citation ID now raises `ValueError`. `ask_docs` maps that to `status="error"` ("Не удалось обработать…") where it used to return `no_answer`. One model glitch from a 1.5B model becomes a user-visible error and an evaluator status mismatch.
3. **Medium — source excerpts are now full 120-word chunks.** The UI shows a wall of text instead of a quote, and `evaluation.json` carries much more corpus text, which matters for the licensing notes in RAG.md. This is acceptable only because the file stays out of git.
4. **Low — overfitting risk in the prompt.** "Never infer a live forecast or invent a current date" targets gold Q19 (audit B8). Keep the rule if it is general policy, but measure it on the holdout.
5. **Low — integration.** `trace` records the inline ranking. If `retrieval.rank` is wired in, build `trace` from the same `ranked` list so traces match what generation saw. `max_tokens` 620 → 450 is fine for short answers, but check that compound answers (Q3, Q9) are not truncated into invalid JSON, which would also surface as `error`.

## Files

- `retrieval.py`: the ranker.
- `retrieval_recall.py`: evidence recall@4, baseline vs `rank`, on live embeddings.
- `docs/` and `.local-models/` stay ignored by git.
