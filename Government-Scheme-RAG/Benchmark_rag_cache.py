"""
Benchmark real response-time savings from semantic caching in your
Government Scheme Assistant (RAG) project.

WHAT THIS GIVES YOU
--------------------
A real, measured number for a resume bullet like:
  "Implemented semantic caching, cutting average response time by X%
   on repeated/similar questions."

HOW TO USE
----------
1. Put this script in your Government-Scheme-RAG folder (same level as
   app.py, augmentation.py, semantic_cache.py, llm.py, etc.)
2. Make sure your .env file with GROQ_API_KEY is present, same as when
   you run the Streamlit app.
3. Run:  python benchmark_rag_cache.py
4. It will:
     - Ask a fresh question (cache miss -> full self-RAG pipeline runs:
       retrieval + LLM answer + LLM self-critique, sometimes a revise pass)
     - Ask the SAME question again (cache hit -> only a fast FAISS lookup,
       no LLM calls at all)
     - Repeat this for several different questions and average the results
     - Print the average miss time, average hit time, and % time saved

NOTE ON HONESTY
---------------
This measures YOUR real setup (your machine, your network, your GROQ
plan's latency). Run it 2-3 times and use a representative/average number
you're comfortable defending in an interview -- don't just cherry-pick the
single best run.
"""

import time
import statistics
from augmentation import self_rag
from semantic_cache import search_cache, add_to_cache

# ---------------------------------------------------------
# Pick a handful of real questions your documents can answer.
# Edit these to match schemes you actually loaded (PM-KISAN,
# PMFBY, PMAY, Startup India, etc.)
# ---------------------------------------------------------
TEST_QUESTIONS = [
    "What is PM-KISAN?",
    "Who is eligible for PM Fasal Bima Yojana?",
    "What are the benefits of PM Awas Yojana?",
    "What is the objective of Startup India?",
    "How can I apply for PM-KISAN?",
]

miss_times = []
hit_times = []

for question in TEST_QUESTIONS:
    print(f"\n--- Question: {question} ---")

    # -------------------------------------------------
    # Cache MISS: full self-RAG pipeline (retrieval + LLM)
    # -------------------------------------------------
    start = time.time()
    result = self_rag(question)
    elapsed_miss = time.time() - start

    answer = result.get("Answer", "") if isinstance(result, dict) else str(result)
    add_to_cache(question, answer)

    print(f"Cache MISS time: {elapsed_miss:.2f}s")
    miss_times.append(elapsed_miss)

    # -------------------------------------------------
    # Cache HIT: same question again, should short-circuit
    # -------------------------------------------------
    start = time.time()
    cached = search_cache(question)
    elapsed_hit = time.time() - start

    if cached is None:
        print("WARNING: expected a cache hit but got a miss — check your "
              "similarity threshold in semantic_cache.py (currently 0.95).")
    else:
        print(f"Cache HIT time:  {elapsed_hit:.4f}s")
        hit_times.append(elapsed_hit)

# ---------------------------------------------------------
# Summary
# ---------------------------------------------------------
if miss_times and hit_times:
    avg_miss = statistics.mean(miss_times)
    avg_hit = statistics.mean(hit_times)
    pct_saved = (avg_miss - avg_hit) / avg_miss * 100

    print("\n================ SUMMARY (use this on your resume) ================")
    print(f"Average cache MISS time (full RAG pipeline): {avg_miss:.2f}s")
    print(f"Average cache HIT time (semantic cache):      {avg_hit:.4f}s")
    print(f"Average time saved on cache hits:              {pct_saved:.1f}%")
    print("=====================================================================")
    print("\nRun this a couple more times and use a representative average --")
    print("network/API latency varies run to run.")
else:
    print("\nCouldn't compute a summary — check the warnings above.")