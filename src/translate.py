import re

TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-ROMANCE-en"

PT_WORDS = set("""
que não uma um uns umas para com por pelo pela como mas seu sua seus suas dela dele ele ela eles elas são
está estão foi era muito também numa num nos nas no na os das dos do da ao aos à às é se quando onde depois
porque garota menina mulher homem livro história
o e de em pra pro pras pros mais sem sobre entre até ou mesmo cada quem tem vai fica outro outra todos tudo esse essa este ainda já nem pai mãe filho filha garoto menino amigo amiga mundo cidade vida guerra
""".split())
EN_WORDS = set("""
the and of to in is that with for his her she he who on by an at from they their it its was were has have
into after when where about girl woman man book story
""".split())
PT_CHARS = re.compile(r"[ãõçáéíóúâêôà]")


def detect_language(text):
    words = re.findall(r"\w+", text.lower())
    pt = sum(w in PT_WORDS for w in words) + sum(bool(PT_CHARS.search(w)) for w in words)
    en = sum(w in EN_WORDS for w in words)
    return "pt" if pt > en else "en"


GLOSSARY = [
    (r"\bbruxo(s?)\b", r"feiticeiro\1"),
    (r"\bhospício(s?)\b", r"manicômio\1"),
]


def apply_glossary(text):
    for pattern, replacement in GLOSSARY:
        text = re.sub(pattern, replacement, text, flags=re.I)
    return text


POST_GLOSSARY = [
    (r"\bassassin[oa]s?\b", r"\b(?<!serial )(?:killer|murderer)(s?)\b", r"assassin\1"),
]


def fix_translation(original, translated):
    for pt_pattern, en_pattern, replacement in POST_GLOSSARY:
        if re.search(pt_pattern, original, flags=re.I):
            translated = re.sub(en_pattern, replacement, translated, flags=re.I)
    return translated


ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "Sr.", "Jr.", "St.", "Prof.", "Lt.", "Capt.", "Gen.")


def sentences_for_translation(text):
    out = []
    for piece in re.split(r"(?<=[.!?])\s+", text.strip()):
        if out and out[-1].endswith(ABBREVIATIONS):
            out[-1] += " " + piece
        elif piece:
            out.append(piece)
    return out


class Translator:
    def __init__(self, model_name=TRANSLATION_MODEL, num_beams=4, prefix=""):
        from transformers import MarianMTModel, MarianTokenizer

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
                generated = self.model.generate(**features, num_beams=self.num_beams)
            out += self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return out

    def translate_by_sentence(self, texts):
        pieces = [sentences_for_translation(t) for t in texts]
        flat = self.translate([s for p in pieces for s in p])
        out, i = [], 0
        for p in pieces:
            out.append(" ".join(flat[i:i + len(p)]))
            i += len(p)
        return out


EN_TO_PT = dict(model_name="Helsinki-NLP/opus-mt-en-ROMANCE", prefix=">>pt_br<< ", num_beams=1)


class TranslatingSearcher:
    def __init__(self, searcher, translator=None):
        self.searcher = searcher
        self.books = searcher.books
        self.translator = translator if translator is not None else Translator()
        self.name = f"{searcher.name} + tradução"

    def prepare(self, queries):
        queries = list(queries)
        pt = [i for i, q in enumerate(queries) if detect_language(q) == "pt"]
        for i, translated in zip(pt, self.translator.translate([apply_glossary(queries[i]) for i in pt])):
            queries[i] = fix_translation(queries[i], translated)
        return queries

    def score(self, queries):
        return self.searcher.score(self.prepare(queries))

    def search(self, query, k=5):
        return self.searcher.search(self.prepare([query])[0], k)
