"""Run one RAGBench question end-to-end (requires Qdrant and Ollama)."""

from __future__ import annotations

import argparse

from ragbench import ConfigEsperimento, PipelineRAG, build_index, load_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("techqa", "cuad"), default="techqa")
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="validation"
    )
    parser.add_argument(
        "--question", help="Use a custom query against the first sample's corpus."
    )
    args = parser.parse_args()

    samples = load_samples(args.dataset, split=args.split, num_samples=1, seed=42)
    if not samples:
        raise RuntimeError(f"Nessun campione disponibile per {args.dataset}/{args.split}.")

    index = build_index(samples, subset=args.dataset, split=args.split)
    try:
        cfg = ConfigEsperimento(
            nome="quickstart",
            chunker=index.chunker_type,
            chunker_kwargs=index.chunker_kwargs or {},
            top_k=5,
        )
        pipeline = PipelineRAG(
            index,
            cfg,
            samples=samples,
            dataset_config=args.dataset,
            scrivi_artefatti=False,
            esperimento="quickstart",
        )
        query = args.question or samples[0].question
        result = pipeline.esegui(query, question_id=0)
        print(f"Query: {query}\n\nRisposta: {result.answer}")
    finally:
        index.chiudi(force=True)


if __name__ == "__main__":
    main()
