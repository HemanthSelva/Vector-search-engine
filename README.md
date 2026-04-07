# Vector Search Engine using FAISS

This repository demonstrates various vector database capabilities using [FAISS (Facebook AI Similarity Search)](https://github.com/facebookresearch/faiss) and [Sentence Transformers](https://www.sbert.net/).

## Tasks Implemented

The `vector_db_tasks.py` script covers four main tasks:

1. **Basic Vector Search**: Generates random vectors, builds a `FlatL2` index, and queries for the top 5 nearest neighbors based on L2 distance.
2. **Semantic Similarity Search**: Uses the `all-MiniLM-L6-v2` Sentence Transformer model to encode AI/ML facts and retrieve the top most similar sentences to a natural language query ("what is deep learning").
3. **Document Retrieval System**: Simulates a small document store with 10 short paragraphs about programming languages and tech stacks. Encodes and indexes them, fetching the top 2 relevant documents for a given user query.
4. **Duplicate Detection**: Identifies near-duplicate sentences or paraphrases from a custom set of sentences by calculating the L2 distances between them and applying a similarity threshold (`< 0.6`).

## Requirements

Ensure you have Python installed. You will need to install the following packages before running the script:

```bash
pip install faiss-cpu sentence-transformers numpy
```

## Running the Code

To execute the tasks and see their outputs in your terminal:

```bash
python vector_db_tasks.py
```