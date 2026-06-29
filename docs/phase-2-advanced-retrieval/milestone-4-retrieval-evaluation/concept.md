# Milestone 4 — Retrieval Evaluation

## 🎯 Goal

Learn how to **measure** whether your retrieval is actually working. Without metrics, you're flying blind — you can't know if Hybrid Search is better than Dense without numbers.

---

## 📖 Concept

### The Problem

In Phase 1 you looked at results and thought "those look relevant." But:
- **Is** chunk #3 actually relevant to the query?
- Would a different retrieval strategy return better chunks?
- If you double K from 3 to 6, does recall improve significantly?

Without evaluation, you cannot answer these questions.

---

## 🔑 The Ground Truth Dataset

Evaluation requires **labeled data** — human judgments of what's relevant:

```python
ground_truth = [
    {
        "query": "What do owners complain about Hunter 350?",
        "relevant_chunk_ids": ["rev_001_c1", "rev_001_c2", "rev_003_c0", "rev_003_c2"]
        # These are the chunks a human expert judged as relevant
    },
    ...
]
```

For Phase 2, we create a small ground truth dataset manually (10 queries). In production, you'd have hundreds labeled by domain experts.

---

## 🔑 Core Metrics

### Precision@K
> "Of the K chunks I retrieved, what fraction are actually relevant?"

```
Precision@K = (# relevant chunks in top-K) / K

Example:  K=3, retrieved: [✅, ❌, ✅]
Precision@3 = 2/3 = 0.667
```

High precision = few false positives.

### Recall@K
> "Of ALL relevant chunks in the database, what fraction did I find in top-K?"

```
Recall@K = (# relevant chunks in top-K) / (# total relevant chunks)

Example: 4 relevant chunks exist, K=3 retrieved [✅, ❌, ✅]
Recall@3 = 2/4 = 0.50
```

High recall = few false negatives.

### F1@K
> Harmonic mean of Precision and Recall — balanced metric.

```
F1@K = 2 × (Precision × Recall) / (Precision + Recall)
```

### Mean Reciprocal Rank (MRR)
> "Where does the first relevant result appear?"

```
MRR = (1/N) × Σ 1/rank_of_first_relevant

Example: 3 queries, first relevant at ranks [1, 3, 2]
MRR = (1/3) × (1/1 + 1/3 + 1/2) = 0.611
```

High MRR = the most relevant chunk appears near the top.

---

## 🔑 Precision vs Recall Trade-off

```
Increasing K:
  K=1: Precision HIGH, Recall LOW  (very picky)
  K=5: Precision MEDIUM, Recall MEDIUM
  K=10: Precision LOW, Recall HIGH  (gets everything but also noise)
```

For RAG, **Precision@3 is most important** — we pass these 3 chunks to the LLM. Noise in the context causes worse answers.

---

## 🔑 What Makes a Good Retrieval System?

| Metric | Phase 1 Baseline | Phase 2 Target |
|---|---|---|
| Precision@3 | ~0.60 | > 0.80 |
| Recall@3 | ~0.45 | > 0.60 |
| MRR | ~0.70 | > 0.85 |

---

## ✅ Success Check

After running `example.py` you should see:
- A labeled ground truth dataset (10 queries)
- Precision@K, Recall@K, F1@K, MRR computed for both Dense and Hybrid
- A comparison table showing Hybrid > Dense on all metrics
- Understanding of which queries the system still gets wrong

---

## 🔗 Next Step

👉 [Milestone 5 — Cross-Encoder Reranking](../milestone-5-reranking/concept.md)
