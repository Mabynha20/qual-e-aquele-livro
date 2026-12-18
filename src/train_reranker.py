import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from search import (FINETUNED, PROCESSED, RERANK_CHUNK_TOKENS, RERANK_POOL_POPULARITY, RERANK_TOP, RERANKER, ROOT,
                    EmbeddingSearcher, HybridSearcher, chunk_text, load_books, log_sitelinks, top_k)
from translate import TranslatingSearcher

BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def main():
    parser = argparse.ArgumentParser(description="Ajusta o reranker com as consultas vagas de treino.")
    parser.add_argument("--lists", nargs="+", default=["consultas_treino_1.csv", "consultas_treino_2.csv"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--negs", type=int, default=7, help="trechos errados por consulta em cada passo")
    args = parser.parse_args()
    random.seed(0)
    torch.manual_seed(0)

    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    books = load_books()
    splits = pd.read_parquet(PROCESSED / "splits.parquet")["split"].to_numpy()
    queries = pd.concat([pd.read_csv(ROOT / "lists" / f, sep=";") for f in args.lists], ignore_index=True)
    assert (splits[queries["book_id"]] == "train").all(), "consulta de treino sobre livro fora do split de treino"

    v1 = EmbeddingSearcher(books, str(FINETUNED))
    hybrid = HybridSearcher(books, embeddings=v1)
    texts = TranslatingSearcher(hybrid).prepare(queries["consulta"])
    pool = hybrid.score(texts) + RERANK_POOL_POPULARITY * log_sitelinks(books)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE)
    encoder = SentenceTransformer(str(FINETUNED), device="cpu")

    def best_chunk(query, book_id):
        chunks = chunk_text(books.at[book_id, "summary"], tok, RERANK_CHUNK_TOKENS)
        e = encoder.encode([query] + chunks, normalize_embeddings=True)
        return chunks[int(np.argmax(e[1:] @ e[0]))]

    groups = []
    for i, (q, b) in enumerate(zip(texts, queries["book_id"])):
        wrong = [c for c in top_k(pool[i], RERANK_TOP) if c != b][:15]
        groups.append((q, best_chunk(q, b), [best_chunk(q, w) for w in wrong]))
    print(f"{len(groups)} consultas de treino")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / (0.1 * steps), (steps - s) / (0.9 * steps)))
    model.train()
    start, step = time.time(), 0
    for epoch in range(args.epochs):
        random.shuffle(groups)
        total = 0.0
        for q, pos, wrong in groups:
            negs = random.sample(wrong, min(args.negs, len(wrong)))
            x = tok([q] * (1 + len(negs)), [pos] + negs, truncation=True, max_length=256, padding=True,
                    return_tensors="pt")
            logits = model(**x).logits.squeeze(-1)
            loss = F.cross_entropy(logits[None], torch.zeros(1, dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            total += loss.item()
        print(f"época {epoch + 1}: perda média {total / len(groups):.3f} ({(time.time() - start) / 60:.0f} min)")
    model.save_pretrained(RERANKER)
    tok.save_pretrained(RERANKER)
    print(f"Salvo em {RERANKER}")


if __name__ == "__main__":
    main()
