# Milestone 1 — Data Ingestion

## 🎯 Goal

Learn how to load structured product/review data into Python so the RAG pipeline has something to work with.

---

## 📖 Concept

### What is Data Ingestion?

Data ingestion is the **first step** in any RAG pipeline. Before you can search reviews or answer questions, you need to:

1. Define what your data looks like (schema/structure)
2. Load it into Python
3. Validate and inspect it

### Why JSON?

We start with JSON because:
- It's human-readable
- It maps directly to Python dicts/lists
- Easy to extend later into a real database (PostgreSQL)

### What Data Does Our Bike RAG Need?

We need two types of data:

**1. Structured Product Data**
```
Bike Name, Category, Engine, Price, Mileage, etc.
```

**2. Unstructured Review Data**
```
Owner reviews, complaints, praises, use-case stories
```

The **RAG pipeline** focuses on the **unstructured reviews** — because those are what users ask questions about.

---

## 🧠 Key Concepts to Understand

### Document
In RAG terminology, a **document** is any piece of text that you want to make searchable. In our case, each review is a document.

### Metadata
Every document has **metadata** — structured fields that describe it:
- `bike_name` — which bike is this review about?
- `reviewer` — who wrote it?
- `rating` — how positive is it?
- `use_case` — city, highway, touring?

Metadata is crucial for **filtering** later (Phase 2).

---

## ✅ Success Check

After running `example.py` you should see:
- Total number of bikes loaded
- Total number of reviews loaded
- A pretty-printed sample review with all metadata fields
- Confirm you can filter reviews by bike name

---

## 🔗 Next Step

👉 [Milestone 2 — Chunking](../milestone-2-chunking/concept.md)
