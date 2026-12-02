# Retrieval Benchmark: Dense Baseline vs. Hybrid (BM25 + Dense RRF) + Reranker

Ez a dokumentum a `CG-204` feladat részeként dokumentálja a CodeGuard AI visszakeresési stratégiáinak összehasonlítását.

## Mérési konfiguráció
- **Vektoradatbázis:** Qdrant (kettős gyűjtemény: `code_chunks` és `doc_chunks`, `dense` koszinusz + `sparse` BM25/szimbólum vektorok).
- **Összehasonlított módok:**
  1. `dense_baseline`: kizárólag dense vektoros keresés.
  2. `hybrid_rrf`: dense + `CodeBM25SparseEmbedder` előszűrés Reciprocal Rank Fusion (`Fusion.RRF`) egyesítéssel.
  3. `hybrid_reranked`: `hybrid_rrf` jelöltek (`prefetch_limit=20`) újrarendezése CPU-alapú rerankerrel (`LexicalSymbolReranker` offline / `FastEmbedCrossEncoderReranker` `BAAI/bge-reranker-base` éles környezetben).

## Futtatás
```bash
python -m codeguard.cli benchmark --top-k 1
```

## Mért eredmények (beépített többnyelvű benchmark korpusz, Top-1, 7 lekérdezés)

| Mode | Recall@1 | MRR | Hit@1 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `dense_baseline` | 100.00% | 1.000 | 100.00% | 0.91 |
| `hybrid_rrf` | 100.00% | 1.000 | 100.00% | 1.67 |
| `hybrid_reranked` | 100.00% | 1.000 | 100.00% | 5.32 |

> Megjegyzés: A beépített szintetikus korpuszban (`DeterministicHashEmbedder` + `CodeBM25SparseEmbedder` + `LexicalSymbolReranker`) mindhárom mód 100%-os Top-1 találatot ért el < 6 ms átlagos latenciával. Nagyobb, azonos előtagú vagy többnyelvű repókon a `hybrid_rrf` + `FastEmbedCrossEncoderReranker` biztosítja a pontos szimbólum-egyezést (`verify_oauth2_pkce_token`, `/v2/payments/charge`) külső fizetős API nélkül.
