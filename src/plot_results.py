"""
Gráfico de resultados para o README: acerto no top 10 (Recall@10) nas 30 consultas
manuais, em inglês e em português, para cada etapa do projeto.

Uso (na raiz do projeto, com a .venv ativa):
    python src/plot_results.py    # lê results/comparacao.csv e salva results/resultados.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "comparacao.csv"
OUT = ROOT / "results" / "resultados.png"

# (rótulo no gráfico, método no CSV usado para EN, método no CSV usado para PT)
STEPS = [
    ("BM25\n(palavras-chave)", "BM25", "BM25"),
    ("MiniLM\noriginal", "Embeddings (all-MiniLM-L6-v2)", "Embeddings (all-MiniLM-L6-v2)"),
    ("MiniLM ajustado\n(fine-tuning)", "Embeddings (minilm-livros)", "Embeddings (minilm-livros)"),
    ("Híbrido\n+ tradução", "Híbrido (BM25 + minilm-livros)", "Híbrido (BM25 + minilm-livros) + tradução"),
    ("Híbrido + tradução\n+ popularidade", "Híbrido (BM25 + minilm-livros) + popularidade",
     "Híbrido (BM25 + minilm-livros) + popularidade + tradução"),
]

# Paleta categórica validada (slots 1 e 2) e tintas de texto/eixos
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, BASELINE = "#191919", "#666666", "#c2c2c2"


def main():
    df = pd.read_csv(CSV)
    r10 = df.set_index(["método", "consultas"])["Recall@10"]
    en = [r10[(m, "teste · manual EN")] * 100 for _, m, _ in STEPS]
    pt = [r10[(m, "teste · manual PT")] * 100 for _, _, m in STEPS]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=150)
    x = np.arange(len(STEPS))
    width = 0.36
    gap = 0.02  # espaço branco entre as barras do mesmo grupo
    for offset, values, color, label in ((-1, en, BLUE, "Descrição em inglês"),
                                         (1, pt, ORANGE, "Descrição em português")):
        pos = x + offset * (width / 2 + gap / 2)
        ax.bar(pos, values, width, color=color, label=label, zorder=2)
        for p, v in zip(pos, values):
            ax.text(p, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=10, color=INK)

    ax.set_xticks(x, [s[0] for s in STEPS], color=INK_2, fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], color=INK_2)
    ax.yaxis.grid(True, color="#e7e7e7", linewidth=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)

    ax.text(0, 1.25, "Livro certo entre os 10 primeiros resultados", transform=ax.transAxes,
            fontsize=14, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.12, "30 descrições vagas escritas à mão, de livros fora do treino (Recall@10).\n"
            "Sem tradução, as descrições em português não funcionam.",
            transform=ax.transAxes, fontsize=10, color=INK_2, va="bottom", linespacing=1.4)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.11), ncol=2, frameon=False,
              fontsize=10, labelcolor=INK_2, handlelength=1, handleheight=1)
    fig.tight_layout()
    fig.savefig(OUT, facecolor="white")
    print(f"Salvo em {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
