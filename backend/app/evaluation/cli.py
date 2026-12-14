"""Command line:  python -m app.evaluation.cli --dataset eval_data/sample_dataset.json [--seed-docs] [--retrieval-only] [--judge]"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.core.exceptions import AppError
from app.db.database import get_sessionmaker
from app.db.models import EvalRun
from app.evaluation.dataset import EVAL_DATA_DIR, load_dataset
from app.evaluation.runner import run_evaluation
from app.services.evaluation_service import seed_dataset_documents


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the SupportPilot evaluation")
    ap.add_argument("--dataset", default=str(EVAL_DATA_DIR / "sample_dataset.json"))
    ap.add_argument("--seed-docs", action="store_true", help="index the dataset's sample documents first (adds them to the knowledge base)")
    ap.add_argument("--retrieval-only", action="store_true", help="skip generation (no LLM calls, no cost)")
    ap.add_argument("--judge", action="store_true", help="also run the LLM groundedness judge (extra LLM calls)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--json", action="store_true", help="print full JSON")
    args = ap.parse_args()

    dataset = load_dataset(args.dataset)
    with get_sessionmaker()() as db:
        if args.seed_docs:
            added = seed_dataset_documents(db, dataset)
            print(f"seeded documents: {added or 'none (already present)'}")
        try:
            report = run_evaluation(db, dataset, with_generation=not args.retrieval_only, use_judge=args.judge)
        except AppError as exc:
            print(f"Evaluation failed: {exc.message}", file=sys.stderr)
            return 1
        if report["missing_documents"]:
            print(f"WARNING: dataset documents not indexed: {report['missing_documents']} (use --seed-docs)", file=sys.stderr)
        if not args.no_save:
            db.add(EvalRun(status="completed", dataset_name=dataset.name, config=report["config"], metrics=report["metrics"],
                           results=report["results"], finished_at=datetime.now(timezone.utc)))
            db.commit()
    print(json.dumps(report if args.json else report["metrics"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
