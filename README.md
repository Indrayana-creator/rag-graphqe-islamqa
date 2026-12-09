# Graph-Based Semantic Query Expansion for RAG on Indonesian Islamic Q&A

A retrieval-augmented question answering (RAG) system for an Indonesian IslamQA corpus (6,117 documents). It replicates **graph-based semantic query expansion** (Purwitasari et al., IES 2025, [DOI 10.1109/IES67184.2025.11160808](https://doi.org/10.1109/IES67184.2025.11160808)) inside a full pipeline. The pipeline covers lexical, dense, and hybrid retrieval, reranking, citation-grounded generation with Gemini, abstention, and human evaluation.

Final project for *Kapita Selekta Sains Data*, Data Science Technology, Faculty of Advanced Technology and Multidiscipline (FTMM), Universitas Airlangga (Group 8, Topic 4, odd semester 2026/2027).

![Streamlit prototype](figures/app_screenshot.png)
<p align="center"><i>Streamlit prototype: grounded answer with clickable source citations (UNAIR theme).</i></p>

![Pipeline](figures/Fig_pipeline.png)

## Key findings

| | Result |
|---|---|
| Graph QE vs BM25 | No meaningful gain. Out of 460 test queries, 423 are unchanged, 11 improve, and 26 get worse. Reported honestly as a negative result. |
| Multilingual dense (mE5) | MRR@10 on paraphrased queries rises from **0.335 → 0.531** (Wilcoxon p = 0.0006). |
| Hybrid BM25/Graph QE + mE5 (RRF) | Best on original queries: MRR@10 **0.736**. |
| Cross-encoder reranking | Paraphrased MRR@10 rises from **0.489 → 0.688**, but long original queries drop. |
| Grounded prompt vs basic prompt | Sentences with citations rise from **9% → 85%** and citation precision from 0.31 → 0.61. It abstains on 100% of out-of-scope questions, but false abstentions rise to 33%. |
| Human evaluation | Two blind raters. Agreement 86–96%, Gwet's AC1 0.80–0.94. The automatic abstention detector matches the raters 99.3% / 94.8% of the time. |

<p align="center"><img src="figures/Fig_retrieval_MRR.png" width="48%"> <img src="figures/Fig_generation_auto.png" width="48%"></p>

## Pipeline

1. **Data audit & cleaning:** duplicates, missing IDs, inconsistent dates, and leftover scraping text. Indonesian subset only.
2. **Chunking:** whole record vs ~150-word paragraph windows with 30-word overlap. Chunk scores are aggregated per document with MaxP.
3. **Retrieval:** BM25 (Sastrawi stemming), RM3, Word2Vec-kNN QE, **Graph QE**, dense LSA / Word2Vec-SIF / `multilingual-e5-small`, and hybrid RRF.
4. **Graph QE:** skip-gram Word2Vec (200-d), then a word graph (top-15 neighbours, cosine ≥ 0.40). Expansion terms are scored by context, ctx(c) = Σ w_sc over the query words, with τ = 0.5, m = 5, and α = 0.1 tuned on the dev set.
5. **Reranking:** logistic-regression learning-to-rank and the cross-encoder `mmarco-mMiniLMv2-L12-H384-v1`.
6. **Generation:** Gemini 3.5 Flash-Lite with a basic prompt and a grounded prompt (every sentence must cite a `[doc_id]`). There is also an extractive baseline with no LLM, which uses a calibrated abstention threshold.
7. **Evaluation:** P@k, R@k, MRR@10, nDCG@10, and Wilcoxon tests for retrieval. Abstention and citation validity, precision, and support for generation. A blind human rubric scoring faithfulness, relevance, correctness, and abstention, with agreement measured by Cohen's κ and Gwet's AC1.

## Repository structure

```
notebook_rag_graphqe.ipynb   # full experiment, with outputs (Indonesian)
app_rag.py                   # Streamlit prototype (UNAIR theme)
queries_paraphrase.csv       # 80 manually paraphrased test queries
queries_unanswerable.csv     # 30 out-of-scope queries
results/                     # final metric tables (CSV)
figures/                     # English figures
assets/, .streamlit/         # logos and app theme
```

## Running

```bash
pip install -r requirements.txt
# place islamqa_dataset.csv (course dataset, not included) in the repo root
jupyter notebook notebook_rag_graphqe.ipynb   # creates outputs/rag_artifacts.pkl
streamlit run app_rag.py
```

The Gemini API key is read from the `GEMINI_API_KEY` environment variable and is never stored. Set `RUN_LLM = False` in the config cell to skip LLM calls.

## Notes

- The dataset, annotation sheets, and model artifacts are not included.
- Answers come from IslamQA articles and are **not fatwas**. The prototype is for research and demonstration only.
- Main reference: D. Purwitasari, M. Maryamah, S. K. Mulia, and I. G. Adillion, "Retrieval with Semantic Query Expansion Using Context-Based Graph Approaches," *IES 2025*, pp. 777–782.
