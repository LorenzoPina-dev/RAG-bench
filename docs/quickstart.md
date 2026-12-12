# Avvio rapido

## Verifica il piano prima di caricare modelli

```powershell
ragbench-rag study --dataset both --plan
```

Per eseguire il confronto di chunking TechQA/CuAD:

```powershell
ragbench-rag chunking-study --dataset both --sizes 64,128,256 --min-chunks 20
```

Per generare una risposta di esempio, con Qdrant e Ollama disponibili:

```powershell
python examples/quickstart.py --dataset techqa --split validation
```

La [guida esperimenti](EXPERIMENTS.md) spiega i denominatori, gli artifact e
come riprendere uno studio. Prima di confrontare le metriche, verificare che
coorte, split e modelli siano identici.
