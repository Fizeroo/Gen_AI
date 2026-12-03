# Gen_AI RAG

`rag.ask_docs(question, topic=None)` returns `status`, `answer`, and `sources`. LM Studio first formulates brief bilingual search queries. Search interleaves their E5 rankings with original-query character TF-IDF and bilingual BM25, using the topic as a soft preference. Generation sees at most eight passages of 72 words. Qwen cites passage IDs and the application supplies the original source text and URL. The numeric check rejects quantities absent from both the question and the cited passages. A separate call to the local chat model checks that the cited passages support the answer. The benchmark also assesses support independently.

## Local setup

Use a Python environment with NumPy installed. From this worktree, extract the documents from your authorized copy of the archive.

```powershell
tar -xf "C:/path/to/RAG_project.zip" --strip-components 1 RAG_project/docs
```

Use the Qwen3 4B and multilingual E5 configuration in [README.md](README.md), then start the loopback HTTP server. Use the exact served IDs from `/v1/models`, or assign aliases with [`lms load --identifier`](https://lmstudio.ai/docs/cli/local-models/load). The cstr E5 conversion failed to load on this Windows machine.

```powershell
(Invoke-RestMethod http://127.0.0.1:1234/v1/models).data | Select-Object id
$env:LM_STUDIO_CHAT_MODEL = "qwen3-4b-instruct-2507"
$env:LM_STUDIO_EMBED_MODEL = "multilingual-e5-small"
$env:LM_STUDIO_EMBED_FAMILY = "e5"
.\.venv\Scripts\python.exe evaluate_rag.py --trace --output evaluation.json
```

The example uses the default aliases. Replace them with the IDs your server reports unless you assign those aliases. For BGE-M3 set the embedding ID and `LM_STUDIO_EMBED_FAMILY=bge-m3`. For the original Nomic embedding model use `nomic`. E5 uses passage and query prefixes, BGE-M3 uses raw text, and Nomic uses its own retrieval prefixes. To override the loopback address use `LM_STUDIO_BASE_URL`. The initial cosine cutoff is 0.55 from the starter implementation and can be calibrated per embedding model with `LM_STUDIO_MIN_SCORE`.

The in-memory index rebuilds when indexed text or citation metadata changes, or when the embedding model ID, embedding prefix, or endpoint changes. Concurrent requests for the same cold index share one build. The chat ID is read on each request.

Identical questions can reuse the generated search phrases and the last verified answer in memory. The answer key includes the model, response language and exact ranked passages. Refusals and technical errors do not enter the answer cache. The cache clears when the process restarts, so restart it after swapping a local model under the same ID.

## Evaluation and provenance

`gold.csv` preserves all 20 original questions. The evaluator routes each input through the trained classifier, records status, links, and timing, exits nonzero on a status or expected-link mismatch, and saves generated answers for manual review. Review semantic support and every citation separately. The gear question's accepted sources allow a navigation answer or a packing answer from the mountain safety article.

The local `docs/` directory contains 11 unchanged files from `RAG_project.zip` (SHA-256 `c194a436eb8b4c9d013e7801f1f49e3d30c449781d6e2b072907a7e4ed6b7374`). `sources.csv` transcribes the archive catalog and records file availability and SHA-256 for each present document. Checked dates retain the original Excel serial values. Five catalog entries have no local file.

The two border files are byte-identical and contain the rules text. Retrieval indexes the rules copy using its catalog URL. The weather file combines ministry registration instructions and a 24.kg article. Retrieval uses the ministry URL for the first section and the article URL printed in the text for the second.

Git excludes the corpus and the default evaluation output, which may contain source excerpts. The catalog leaves the weather license unresolved and describes the WMS abstract as an educational-use copy. The supplied Wikivoyage adaptations are marked CC BY-SA 3.0. Confirm redistribution rights and any attribution or share-alike obligations before distributing source copies. For model conversions, check the license and provenance of the specific GGUF artifact. The upstream model cards list Apache-2.0 for Qwen and MIT for E5 and BGE-M3. [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), [E5](https://huggingface.co/intfloat/multilingual-e5-small), [BGE-M3](https://huggingface.co/BAAI/bge-m3).
