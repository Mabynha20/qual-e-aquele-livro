| Método | Consultas | n | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|
| BM25 | val · auto | 1396 | 95.8% | 98.9% | 99.1% | 0.971 |
| BM25 | teste · auto | 1410 | 95.2% | 98.5% | 99.1% | 0.967 |
| BM25 | teste · manual EN | 30 | 36.7% | 60.0% | 76.7% | 0.483 |
| BM25 | teste · manual PT | 30 | 0.0% | 0.0% | 0.0% | 0.004 |
| BM25 + tradução | val · auto | 1396 | 95.8% | 98.9% | 99.1% | 0.971 |
| BM25 + tradução | teste · auto | 1410 | 95.2% | 98.5% | 99.1% | 0.967 |
| BM25 + tradução | teste · manual EN | 30 | 36.7% | 60.0% | 76.7% | 0.483 |
| BM25 + tradução | teste · manual PT | 30 | 33.3% | 63.3% | 73.3% | 0.471 |
| Embeddings (all-MiniLM-L6-v2) | val · auto | 1396 | 53.0% | 66.0% | 71.3% | 0.591 |
| Embeddings (all-MiniLM-L6-v2) | teste · auto | 1410 | 53.3% | 66.3% | 70.1% | 0.594 |
| Embeddings (all-MiniLM-L6-v2) | teste · manual EN | 30 | 16.7% | 30.0% | 40.0% | 0.232 |
| Embeddings (all-MiniLM-L6-v2) | teste · manual PT | 30 | 0.0% | 0.0% | 0.0% | 0.003 |
| Embeddings (all-MiniLM-L6-v2) + tradução | val · auto | 1396 | 53.0% | 66.0% | 71.3% | 0.591 |
| Embeddings (all-MiniLM-L6-v2) + tradução | teste · auto | 1410 | 53.3% | 66.3% | 70.1% | 0.594 |
| Embeddings (all-MiniLM-L6-v2) + tradução | teste · manual EN | 30 | 16.7% | 30.0% | 40.0% | 0.232 |
| Embeddings (all-MiniLM-L6-v2) + tradução | teste · manual PT | 30 | 13.3% | 20.0% | 26.7% | 0.180 |
| Embeddings (minilm-livros) | val · auto | 1396 | 86.2% | 93.1% | 94.7% | 0.893 |
| Embeddings (minilm-livros) | teste · auto | 1410 | 87.2% | 93.8% | 95.5% | 0.902 |
| Embeddings (minilm-livros) | teste · manual EN | 30 | 33.3% | 46.7% | 56.7% | 0.407 |
| Embeddings (minilm-livros) | teste · manual PT | 30 | 0.0% | 0.0% | 0.0% | 0.007 |
| Embeddings (minilm-livros) + tradução | val · auto | 1396 | 86.2% | 93.1% | 94.7% | 0.893 |
| Embeddings (minilm-livros) + tradução | teste · auto | 1410 | 87.2% | 93.8% | 95.5% | 0.902 |
| Embeddings (minilm-livros) + tradução | teste · manual EN | 30 | 33.3% | 46.7% | 56.7% | 0.407 |
| Embeddings (minilm-livros) + tradução | teste · manual PT | 30 | 16.7% | 33.3% | 43.3% | 0.253 |
| Híbrido (BM25 + minilm-livros) | val · auto | 1396 | 95.1% | 98.7% | 99.3% | 0.967 |
| Híbrido (BM25 + minilm-livros) | teste · auto | 1410 | 95.5% | 99.0% | 99.8% | 0.970 |
| Híbrido (BM25 + minilm-livros) | teste · manual EN | 30 | 40.0% | 70.0% | 86.7% | 0.541 |
| Híbrido (BM25 + minilm-livros) | teste · manual PT | 30 | 0.0% | 0.0% | 0.0% | 0.004 |
| Híbrido (BM25 + minilm-livros) + tradução | val · auto | 1396 | 95.1% | 98.7% | 99.3% | 0.967 |
| Híbrido (BM25 + minilm-livros) + tradução | teste · auto | 1410 | 95.5% | 99.0% | 99.8% | 0.970 |
| Híbrido (BM25 + minilm-livros) + tradução | teste · manual EN | 30 | 40.0% | 70.0% | 86.7% | 0.541 |
| Híbrido (BM25 + minilm-livros) + tradução | teste · manual PT | 30 | 43.3% | 63.3% | 80.0% | 0.554 |
| Híbrido (BM25 + minilm-livros) + popularidade | val · auto | 1396 | 78.1% | 98.4% | 99.1% | 0.875 |
| Híbrido (BM25 + minilm-livros) + popularidade | teste · auto | 1410 | 82.8% | 98.7% | 99.6% | 0.902 |
| Híbrido (BM25 + minilm-livros) + popularidade | teste · manual EN | 30 | 50.0% | 86.7% | 96.7% | 0.644 |
| Híbrido (BM25 + minilm-livros) + popularidade | teste · manual PT | 30 | 0.0% | 6.7% | 6.7% | 0.021 |
| Híbrido (BM25 + minilm-livros) + popularidade + tradução | val · auto | 1396 | 78.1% | 98.4% | 99.1% | 0.875 |
| Híbrido (BM25 + minilm-livros) + popularidade + tradução | teste · auto | 1410 | 82.8% | 98.7% | 99.6% | 0.902 |
| Híbrido (BM25 + minilm-livros) + popularidade + tradução | teste · manual EN | 30 | 50.0% | 86.7% | 96.7% | 0.644 |
| Híbrido (BM25 + minilm-livros) + popularidade + tradução | teste · manual PT | 30 | 53.3% | 76.7% | 93.3% | 0.635 |
| Híbrido (BM25 + minilm-livros + bge-base-en-v1.5) + reranker + popularidade | val · auto | 1396 | 72.9% | 94.3% | 97.3% | 0.826 |
| Híbrido (BM25 + minilm-livros + bge-base-en-v1.5) + reranker + popularidade | teste · auto | 1410 | 74.8% | 94.3% | 98.2% | 0.834 |
| Híbrido (BM25 + minilm-livros + bge-base-en-v1.5) + reranker + popularidade | teste · manual EN | 30 | 76.7% | 96.7% | 100.0% | 0.861 |
| Híbrido (BM25 + minilm-livros + bge-base-en-v1.5) + reranker + popularidade | teste · manual PT | 30 | 3.3% | 6.7% | 13.3% | 0.056 |
| Híbrido (BM25 + minilm-livros + bge-base-en-v1.5) + reranker + popularidade + tradução | val · auto | 1396 | 72.9% | 94.3% | 97.3% | 0.826 |
| Híbrido (BM25 + minilm-livros + bge-base-en-v1.5) + reranker + popularidade + tradução | teste · auto | 1410 | 74.8% | 94.3% | 98.2% | 0.834 |
| Híbrido (BM25 + minilm-livros + bge-base-en-v1.5) + reranker + popularidade + tradução | teste · manual EN | 30 | 76.7% | 96.7% | 100.0% | 0.861 |
| Híbrido (BM25 + minilm-livros + bge-base-en-v1.5) + reranker + popularidade + tradução | teste · manual PT | 30 | 76.7% | 93.3% | 93.3% | 0.837 |
