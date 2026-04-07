<div align="center">
  
# 🚀 FAISS Vector Search Engine

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-orange?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)
[![Sentence-Transformers](https://img.shields.io/badge/Sentence--Transformers-all--MiniLM--L6--v2-green?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

*An advanced demonstration of high-dimensional vector similarity search, semantic document retrieval, and near-duplicate detection using Facebook's AI Similarity Search (FAISS).*

</div>

---

## 📖 Overview

Welcome to the **FAISS Vector Search Engine** repository! This project serves as a comprehensive, hands-on implementation of vector database concepts. By combining the power of **FAISS** with **HuggingFace's Sentence Transformers**, we unlock incredibly fast and robust semantic search capabilities.

Whether you're building a Retrieval-Augmented Generation (RAG) pipeline, a recommendation system, or just learning about vector embeddings, this repository covers the most critical foundational tasks.

## ✨ Core Features & Tasks

This project is meticulously divided into four actionable tasks, each demonstrating a unique vector operations workflow:

### 🎯 Task 1: High-Speed Basic Vector Search
- Generates high-dimensional dummy embeddings.
- Constructs a baseline `IndexFlatL2` FAISS index.
- Showcases exact nearest-neighbor matching using Euclidean distance (L2).

### 🧠 Task 2: Deep Semantic Similarity Search
- Leverages the powerful `all-MiniLM-L6-v2` transformer model to convert text into dense semantic embeddings.
- Maps natural language questions (e.g., *"what is deep learning"*) to contextually relevant factual sentences.

### 📚 Task 3: Context-Aware Document Retrieval System
- Simulates a robust document store containing tech-stack definitions.
- Encodes, indexes, and retrieves top relevant documents based on user queries, forming the backbone mechanics of a modern search engine.

### 🔍 Task 4: Near-Duplicate Detection Engine
- Utilizes L2 distance thresholding to detect paraphrased phrases.
- Automatically clusters and flags semantically identical sentences without relying on exact keyword matching.

---

## 🛠️ Quick Start Guide

### Prerequisites
Make sure you have **Python 3.8+** installed on your system. 

### 1. Clone the Repository
```bash
git clone https://github.com/HemanthSelva/Vector-search-engine.git
cd Vector-search-engine
```

### 2. Install Dependencies
Install the required machine learning and computation libraries using `pip`:
```bash
pip install faiss-cpu sentence-transformers numpy
```
*(Note: If you have a compatible NVIDIA GPU, you can replace `faiss-cpu` with `faiss-gpu` for accelerated performance).*

### 3. Ignite the Engine
Execute the standalone tasks script. The terminal will output beautiful, sectored logs demonstrating each feature live!
```bash
python vector_db_tasks.py
```

---

## 💡 Why FAISS?
Traditional databases search for exact keyword matches. **FAISS** (Facebook AI Similarity Search) operates on **dense vectors** (like those produced by neural networks), allowing for *semantic* search. It is highly optimized for billion-scale datasets, ensuring similarity matching is executed in milliseconds.

## 🤝 Contribution
Contributions, issues, and feature requests are welcome! Feel free to check [issues page](https://github.com/HemanthSelva/Vector-search-engine/issues). If you want to contribute to the code, simply fork the repository and submit a pull request.

<div align="center">
  <i>Built with ❤️ for the AI & Open Source Community.</i>
</div>