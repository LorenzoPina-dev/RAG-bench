import os
import subprocess
import sys

os.environ.setdefault("OPENSSL_CONF", "/dev/null")

SCRIPTS = [
    "esperimento_0_baseline.py",
    "esperimento_1_chunking.py",
    "esperimento_2_retrieval.py",
    "esperimento_3_reranking.py",
    "esperimento_4_query_processing.py",
    "esperimento_5_prompting.py",
    "esperimento_6_chunking_metrics.py",
]


def main():
    for script in SCRIPTS:
        print(f"\n{'=' * 70}\nEsecuzione: {script}\n{'=' * 70}", flush=True)
        result = subprocess.run([sys.executable, script])
        if result.returncode != 0:
            raise SystemExit(
                f"Esperimento {script} terminato con codice {result.returncode}"
            )
    print("\nTutti gli esperimenti sono terminati. Genero il report...")
    subprocess.run([sys.executable, "report.py"], check=True)


if __name__ == "__main__":
    main()
