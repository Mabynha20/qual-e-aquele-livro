"""
Demo "Qual é aquele livro?": encontra um livro a partir de uma lembrança vaga do enredo.

Busca híbrida (BM25 + MiniLM ajustado para a tarefa), com tradução automática
das consultas em português. Os arquivos de data/ e model/ são gerados por
src/export_gradio.py (no repositório do projeto). A demo publicada é a
versão estática em demo/, que roda no navegador.
"""

import html
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from search import BM25Searcher, EmbeddingSearcher, HybridSearcher, PopularityBoost
from translate import EN_TO_PT, TranslatingSearcher, Translator

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPO_URL = "https://github.com/Mabynha20/qual-e-aquele-livro"

# ---------------------------------------------------------------------------
# Carrega tudo uma vez, na inicialização
# ---------------------------------------------------------------------------

books = pd.read_parquet(DATA / "books.parquet")
chunks = pd.read_parquet(DATA / "chunks.parquet")
model = SentenceTransformer(str(HERE / "model"), device="cpu")
embeddings = EmbeddingSearcher.from_precomputed(
    books, model, chunks["book_id"], chunks["text"], np.load(DATA / "chunk_embeddings.npy"), "minilm-livros")
hybrid = PopularityBoost(HybridSearcher(books, bm25=BM25Searcher(books), embeddings=embeddings))
translating = TranslatingSearcher(hybrid)
to_portuguese = Translator(**EN_TO_PT)  # traduz os trechos dos resultados


# ---------------------------------------------------------------------------
# Busca
# ---------------------------------------------------------------------------

def book_card(rank, book, excerpt, translated=False, pending=False):
    """excerpt: trecho do resumo (em inglês ou já traduzido); pending: tradução ainda em andamento."""
    esc = html.escape
    author = book.author if isinstance(book.author, str) and book.author else "autor desconhecido"
    genres = "".join(f"<span class='chip'>{esc(g)}</span>" for g in (book.genres if book.genres is not None else []))
    # Título brasileiro só quando é conhecido (lista curada ou Wikipédia); nunca traduzido à máquina.
    title_br = book.title_br if isinstance(book.title_br, str) and book.title_br else None
    title = title_br or book.title
    original_title = f"<div class='original'>Título original: {esc(book.title)}</div>" if title_br else ""
    note = " · traduzindo…" if pending else (" · tradução automática" if translated else "")
    return f"""
    <div class="card">
      <div class="rank">{rank}</div>
      <div class="body">
        <div class="title">{esc(title)}</div>
        {original_title}
        <div class="meta">{esc(author)} · {book.year}</div>
        <div class="chips">{genres}</div>
        <details class="why">
          <summary>Por que esse livro?</summary>
          <p>Parte do resumo do enredo que mais combina com a sua descrição{note}:</p>
          <p class="excerpt">{esc(excerpt)}</p>
          <a href="{esc(book.url)}" target="_blank" rel="noopener">Ler o resumo completo na Wikipédia ↗</a>
        </details>
      </div>
    </div>"""


def render(query, english, results, excerpts, translated=False, pending=False):
    parts = []
    if english != query:
        parts.append(f"<p class='translated'>Consulta traduzida para a busca: <em>{html.escape(english)}</em></p>")
    parts += [book_card(rank, book, excerpt, translated, pending)
              for rank, (book, excerpt) in enumerate(zip(results.itertuples(), excerpts), start=1)]
    return "".join(parts)


def search(query, k, excerpts_in_portuguese=True):
    """Gerador: mostra os livros na hora e, se pedido, troca os trechos pela tradução quando ela termina."""
    query = (query or "").strip()
    if not query:
        yield "<p class='hint'>Descreva o que você lembra da história: personagens, cenário, reviravoltas...</p>"
        return
    english = translating.prepare([query])[0]
    results = hybrid.search(english, int(k))
    originals = embeddings.best_chunks(english, results["book_id"])
    yield render(query, english, results, originals, pending=excerpts_in_portuguese)
    if excerpts_in_portuguese:
        yield render(query, english, results, to_portuguese.translate_by_sentence(originals), translated=True)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

CSS = """
.gradio-container { max-width: 860px !important; margin: 0 auto; }
#header h1 { margin-bottom: 0.2em; }
.card { display: flex; gap: 14px; padding: 14px 16px; margin: 10px 0;
        border: 1px solid var(--border-color-primary); border-radius: 12px;
        background: var(--block-background-fill); }
.rank { flex: 0 0 34px; height: 34px; border-radius: 50%; display: flex; align-items: center;
        justify-content: center; font-weight: 700; color: white; background: var(--color-accent); }
.body { flex: 1; min-width: 0; }
.title { font-size: 1.25em; font-weight: 700; color: var(--body-text-color); line-height: 1.25; }
.original { color: var(--body-text-color-subdued); font-size: 0.88em; font-style: italic; }
.meta { color: var(--body-text-color-subdued); font-size: 0.92em; margin: 2px 0 6px; }
.chip { display: inline-block; font-size: 0.78em; padding: 1px 9px; margin: 0 6px 4px 0;
        border-radius: 999px; border: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); }
.why { margin-top: 4px; font-size: 0.9em; color: var(--body-text-color-subdued); }
.why summary { cursor: pointer; color: var(--color-accent); font-weight: 600; }
.why p { margin: 6px 0; }
.why .excerpt { color: var(--body-text-color); line-height: 1.45; padding-left: 10px;
                border-left: 3px solid var(--border-color-primary); }
.translated, .hint { color: var(--body-text-color-subdued); }
"""

EXAMPLES = [
    ["mulher tenta se matar e acorda numa biblioteca onde cada livro é uma versão da vida dela com escolhas diferentes"],
    ["atriz velha de hollywood conta para uma jornalista a história dos vários casamentos e do amor secreto da vida dela"],
    ["assassina tirada de uma mina de sal para competir num torneio e virar a campeã do rei"],
    ["no aniversário de casamento a esposa desaparece e o marido vira suspeito, mas ela armou tudo"],
    ["televised fight to the death between kids from poor districts, she volunteers to save her little sister"],
    ["human girl taken to a faerie land as payment for killing a wolf, falls for the masked lord"],
]

ABOUT = f"""
### Como funciona
1. **Tradução:** consultas em português são traduzidas para o inglês (MarianMT), porque os resumos estão em inglês.
2. **BM25:** encontra livros pelas palavras marcantes da descrição ("vampiro", "mina de sal").
3. **Embeddings:** um MiniLM ajustado com aprendizado contrastivo em PyTorch encontra livros pelo *sentido*,
   mesmo com outras palavras. Cada resumo é dividido em trechos; vale o trecho mais parecido.
4. **Fusão (RRF):** os dois rankings são combinados; um livro bem colocado nos dois sobe.
5. **Popularidade:** um pequeno bônus para livros conhecidos (com página na Wikipédia em muitos idiomas)
   desempata descrições que servem para muitos livros, como "garota se apaixona por um vampiro".

### Resultados (30 descrições vagas escritas à mão, livros fora do treino)
| Método | Acerto no top 10 (EN) | Acerto no top 10 (PT) |
|---|---|---|
| BM25 | 76,7% | 0% |
| MiniLM original | 40,0% | 0% |
| MiniLM ajustado | 56,7% | 0% |
| Híbrido + tradução | 86,7% | 80,0% |
| **Híbrido + tradução + popularidade** | **96,7%** | **93,3%** |

As 30 descrições são de livros populares, o que favorece o bônus de popularidade. Em livros sorteados
da base, o acerto no top 10 quase não muda (99,8% → 99,6%), mas o livro certo cai do 1º lugar com mais frequência.

Base: **9.522 romances** (2000-2026) com resumo de enredo na Wikipédia em inglês, com foco em livros
contemporâneos (fantasia, romance, jovem adulto, thriller). Os resumos são da Wikipédia,
sob a licença [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); cada resultado leva à página original.
Os títulos em português são os das **edições brasileiras** (lista revisada à mão + Wikipédia em português), nunca
traduções automáticas; quando o título brasileiro não é conhecido, aparece o título original.

Código, dados e avaliação completa: [{REPO_URL.removeprefix("https://")}]({REPO_URL})
"""

with gr.Blocks(title="Qual é aquele livro?") as demo:
    gr.Markdown("# 📚 Qual é aquele livro?\nLembra da história mas esqueceu o nome? Descreva o que você lembra, "
                "em português ou inglês, e eu digo quais livros podem ser, do mais provável para o menos provável.",
                elem_id="header")
    with gr.Row():
        query = gr.Textbox(label="O que você lembra?", lines=2, scale=5, autofocus=True,
                           placeholder="ex.: dois mágicos treinados desde crianças para um duelo dentro de um circo que só abre à noite")
        k = gr.Slider(1, 10, value=10, step=1, label="Quantos livros mostrar", scale=1)
    with gr.Row():
        button = gr.Button("Descobrir o livro", variant="primary", scale=5)
        in_portuguese = gr.Checkbox(value=True, label="Resumos em português", scale=1,
                                    info="tradução automática dos trechos em \"Por que esse livro?\"")
    output = gr.HTML()
    gr.Examples(EXAMPLES, inputs=query, label="Experimente buscar por:")
    with gr.Accordion("Como funciona e resultados", open=False):
        gr.Markdown(ABOUT)

    gr.on([button.click, query.submit], search, inputs=[query, k, in_portuguese], outputs=output, api_name="buscar")

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo"), css=CSS)
