---
title: Qual é aquele livro?
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.31.0
python_version: "3.13"
app_file: app.py
pinned: false
license: cc-by-sa-4.0
short_description: Encontre um livro a partir de uma lembrança vaga do enredo
---

# Qual é aquele livro?

Busca semântica de livros por descrições vagas do enredo, em português ou inglês.
Combina BM25 e um MiniLM ajustado com aprendizado contrastivo em PyTorch, com
tradução automática das consultas em português e um pequeno bônus de popularidade.
Os títulos em português são os das edições brasileiras.

- Código, dados e avaliação: https://github.com/Mabynha20/qual-e-aquele-livro
- Resumos de enredo: Wikipédia em inglês, licença [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
