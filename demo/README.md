---
title: Qual é aquele livro?
emoji: 📚
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: cc-by-sa-4.0
short_description: Descubra um livro a partir de uma lembrança vaga do enredo
---

# Qual é aquele livro?

Busca semântica de livros por descrições vagas do enredo, em português ou inglês, rodando
inteira no navegador (transformers.js): BM25 + um MiniLM ajustado com aprendizado contrastivo
em PyTorch + bge-base-en-v1.5, fundidos por Reciprocal Rank Fusion, e um reranker (cross-encoder)
ajustado que relê os 30 primeiros, com tradução automática das consultas em
português (MarianMT) e um pequeno bônus de popularidade. Os títulos em português são os das
edições brasileiras.

- Código, dados e avaliação: https://github.com/Mabynha20/qual-e-aquele-livro
- Resumos de enredo: Wikipédia em inglês, licença [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
