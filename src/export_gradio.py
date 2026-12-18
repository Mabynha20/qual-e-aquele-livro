import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from search import FINETUNED, EmbeddingSearcher, load_books

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "app_gradio"
SPACE_NAME = "qual-e-aquele-livro-gradio"
BOOK_COLUMNS = ["book_id", "title", "title_br", "author", "year", "genres", "summary", "url", "sitelinks"]


def export():
    data = SPACE / "data"
    data.mkdir(parents=True, exist_ok=True)

    books = load_books()
    titles_br = ROOT / "data" / "processed" / "titles_br.parquet"
    if titles_br.exists():
        books = books.merge(pd.read_parquet(titles_br)[["book_id", "title_br"]], on="book_id", how="left")
    else:
        print("Aviso: data/processed/titles_br.parquet não existe (rode src/titles_br.py); sem títulos brasileiros.")
        books["title_br"] = None
    books[BOOK_COLUMNS].to_parquet(data / "books.parquet", index=False)

    searcher = EmbeddingSearcher(books, str(FINETUNED))
    pd.DataFrame({"book_id": searcher.chunk_book, "text": searcher.chunk_texts}).to_parquet(
        data / "chunks.parquet", index=False)
    np.save(data / "chunk_embeddings.npy", searcher.chunk_embeddings.astype(np.float16))

    shutil.copytree(FINETUNED, SPACE / "model", dirs_exist_ok=True, ignore=shutil.ignore_patterns("README.md"))
    for name in ("search.py", "translate.py"):
        shutil.copy2(ROOT / "src" / name, SPACE / name)

    size = sum(f.stat().st_size for f in SPACE.rglob("*") if f.is_file()) / 1e6
    print(f"Pasta app_gradio/ pronta ({size:.0f} MB): {len(books)} livros, {len(searcher.chunk_book)} pedaços.")


def upload():
    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{SPACE_NAME}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=SPACE, repo_id=repo_id, repo_type="space",
                      ignore_patterns=["__pycache__/*", "*.pyc", ".gradio/*", "flagged/*"],
                      commit_message="Atualiza a demo")
    print(f"Enviado! O Space leva alguns minutos para instalar e iniciar: https://huggingface.co/spaces/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Prepara (e envia) a demo do Hugging Face Spaces.")
    parser.add_argument("--upload", action="store_true", help="envia a pasta app_gradio/ para um Space em Gradio (exige o plano PRO)")
    args = parser.parse_args()
    export()
    if args.upload:
        upload()


if __name__ == "__main__":
    main()
