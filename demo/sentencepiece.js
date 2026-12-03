// Tokenizador SentencePiece Unigram (o mesmo algoritmo do MarianTokenizer do Python), para os tradutores.
// O tokenizador de Marian do transformers.js é aproximado e às vezes corta palavras de outro jeito,
// o que estragava traduções ("oxford" -> "bloford"). O vocabulário vem de data/spm_*.json
// (gerado por src/export_demo.py). Conferido contra o Python: mesmos ids nas frases de teste.

const UNK_PENALTY = 10; // igual ao SentencePiece: nota de um caractere desconhecido = menor nota - 10
const LANG_CODE = />>.+?<</g;

export class SentencePieceUnigram {
  constructor({ pieces, scores, ids, min_score, unk_id, eos_id, lang_ids }) {
    this.vocab = new Map(pieces.map((p, i) => [p, i]));
    this.scores = scores;
    this.ids = ids;
    this.unkScore = min_score - UNK_PENALTY;
    this.unkId = unk_id;
    this.eosId = eos_id;
    this.langIds = lang_ids;
    this.maxLen = Math.max(...pieces.map((p) => [...p].length));
  }

  // Normalização "nmt_nfkc" (o essencial dela): NFKC, espaços extras removidos, "▁" no lugar dos espaços.
  normalize(text) {
    const clean = text.normalize("NFKC").replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "")
      .replace(/\s+/g, " ").trim();
    return clean ? "▁" + clean.replaceAll(" ", "▁") : "";
  }

  // Viterbi: a divisão em peças com a maior soma de notas.
  pieces(text) {
    const chars = [...this.normalize(text)];
    const n = chars.length;
    const best = new Float64Array(n + 1).fill(-Infinity);
    const from = new Int32Array(n + 1);
    const piece = new Array(n + 1);
    best[0] = 0;
    for (let start = 0; start < n; start++) {
      if (best[start] === -Infinity) continue;
      let s = "";
      let matched = false;
      for (let end = start + 1; end <= Math.min(n, start + this.maxLen); end++) {
        s += chars[end - 1];
        const id = this.vocab.get(s);
        if (id === undefined) continue;
        if (end === start + 1) matched = true;
        const score = best[start] + this.scores[id];
        if (score > best[end]) { best[end] = score; from[end] = start; piece[end] = s; }
      }
      if (!matched) { // caractere fora do vocabulário vira <unk>
        const score = best[start] + this.unkScore;
        if (score > best[start + 1]) { best[start + 1] = score; from[start + 1] = start; piece[start + 1] = null; }
      }
    }
    const out = [];
    for (let end = n; end > 0; end = from[end]) out.push(piece[end] === null ? { unk: chars.slice(from[end], end).join("") } : piece[end]);
    out.reverse();
    // como o SentencePiece, junta <unk> seguidos numa peça só
    return out.filter((p, i) => !(p.unk !== undefined && i > 0 && out[i - 1].unk !== undefined));
  }

  // Igual a MarianTokenizer(text).input_ids: códigos de idioma (>>pt_br<<) primeiro, depois as peças e </s>.
  encode(text) {
    const codes = (text.match(LANG_CODE) ?? []).map((c) => this.langIds[c] ?? this.unkId);
    const ids = this.pieces(text.replace(LANG_CODE, "")).map((p) => (typeof p === "string" ? this.ids[this.vocab.get(p)] : this.unkId));
    return [...codes, ...ids, this.eosId];
  }
}
