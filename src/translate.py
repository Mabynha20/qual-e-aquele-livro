"""
Consultas em português: detecta o idioma e traduz para o inglês antes da busca.

Os resumos da base estão em inglês. Em vez de trocar o modelo de busca, a
consulta em PT é traduzida (modelo MarianMT opus-mt-ROMANCE-en, ~300 MB, roda
na CPU) e segue para o buscador de sempre. Consultas em inglês passam direto.

Uso como "embrulho" de qualquer buscador:
    searcher = TranslatingSearcher(HybridSearcher(books, ...))
    searcher.search("garota que vira cavaleira de dragão")

Na demo, os trechos dos resultados também podem ser traduzidos para o português:
    Translator(**EN_TO_PT).translate_by_sentence(trechos)
"""

import re

TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-ROMANCE-en"

# Palavras muito frequentes em cada idioma (e raras no outro)
PT_WORDS = set("""
que não uma um uns umas para com por pelo pela como mas seu sua seus suas dela dele ele ela eles elas são
está estão foi era muito também numa num nos nas no na os das dos do da ao aos à às é se quando onde depois
porque garota menina mulher homem livro história
""".split())
EN_WORDS = set("""
the and of to in is that with for his her she he who on by an at from they their it its was were has have
into after when where about girl woman man book story
""".split())
PT_CHARS = re.compile(r"[ãõçáéíóúâêôà]")


def detect_language(text):
    """'pt' ou 'en', contando palavras típicas de cada idioma e letras acentuadas."""
    words = re.findall(r"\w+", text.lower())
    pt = sum(w in PT_WORDS for w in words) + sum(bool(PT_CHARS.search(w)) for w in words)
    en = sum(w in EN_WORDS for w in words)
    return "pt" if pt > en else "en"


# Palavras que o tradutor erra de um jeito que atrapalha a busca: troca, antes de
# traduzir, por um sinônimo que ele traduz certo ("bruxo" sai "witch", bruxa;
# "hospício" sai "hospital"). Mesma lista em demo/app.js.
GLOSSARY = [
    (r"\bbruxo(s?)\b", r"feiticeiro\1"),
    (r"\bhospício(s?)\b", r"manicômio\1"),
]


def apply_glossary(text):
    for pattern, replacement in GLOSSARY:
        text = re.sub(pattern, replacement, text, flags=re.I)
    return text


ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "Sr.", "Jr.", "St.", "Prof.", "Lt.", "Capt.", "Gen.")


def sentences_for_translation(text):
    """Divide em frases, sem cortar em abreviações como "Mr." ou "Dr."."""
    out = []
    for piece in re.split(r"(?<=[.!?])\s+", text.strip()):
        if out and out[-1].endswith(ABBREVIATIONS):
            out[-1] += " " + piece
        elif piece:
            out.append(piece)
    return out


class Translator:
    """
    Tradução com MarianMT (carregado só quando usado).
    Padrão: PT -> EN, para as consultas. Com EN_TO_PT, traduz os trechos dos resultados.
    """

    def __init__(self, model_name=TRANSLATION_MODEL, num_beams=4, prefix=""):
        """prefix: código do idioma de destino, exigido por modelos com vários idiomas (ex.: ">>pt_br<< ")."""
        from transformers import MarianMTModel, MarianTokenizer  # importa só quando usado (é pesado)

        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name).eval()
        self.num_beams = num_beams
        self.prefix = prefix

    def translate(self, texts, batch_size=16):
        import torch

        texts = [self.prefix + t for t in texts]
        out = []
        for start in range(0, len(texts), batch_size):
            features = self.tokenizer(texts[start:start + batch_size], return_tensors="pt",
                                      padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                # o limite de tamanho da tradução vem da configuração do próprio modelo (max_length)
                generated = self.model.generate(**features, num_beams=self.num_beams)
            out += self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return out

    def translate_by_sentence(self, texts):
        """
        Traduz textos de várias frases, uma frase por vez (todas num lote só).
        Com várias frases de uma vez, o modelo às vezes pula frases inteiras.
        """
        pieces = [sentences_for_translation(t) for t in texts]
        flat = self.translate([s for p in pieces for s in p])
        out, i = [], 0
        for p in pieces:
            out.append(" ".join(flat[i:i + len(p)]))
            i += len(p)
        return out


EN_TO_PT = dict(model_name="Helsinki-NLP/opus-mt-en-ROMANCE", prefix=">>pt_br<< ", num_beams=1)


class TranslatingSearcher:
    """Traduz as consultas em português e repassa tudo para o buscador embrulhado."""

    def __init__(self, searcher, translator=None):
        self.searcher = searcher
        self.books = searcher.books
        self.translator = translator if translator is not None else Translator()
        self.name = f"{searcher.name} + tradução"

    def prepare(self, queries):
        """Consultas prontas para a busca (as em PT, traduzidas)."""
        queries = list(queries)
        pt = [i for i, q in enumerate(queries) if detect_language(q) == "pt"]
        for i, translated in zip(pt, self.translator.translate([apply_glossary(queries[i]) for i in pt])):
            queries[i] = translated
        return queries

    def score(self, queries):
        return self.searcher.score(self.prepare(queries))

    def search(self, query, k=5):
        return self.searcher.search(self.prepare([query])[0], k)
