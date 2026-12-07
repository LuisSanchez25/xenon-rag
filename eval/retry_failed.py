#!/usr/bin/env python
"""Re-run only the questions that failed in an existing answers file.

    python eval/retry_failed.py eval/answers_gemini.json

A run that hits the daily quota part-way through leaves the remaining rows as
"<<ERROR: ...>>" strings. Re-running the whole set would burn requests on
questions that already answered fine, so this retries only the failures and
writes them back in place.

    --dry-run     list what would be retried, without calling anything
    --also-fragments
                  additionally retry answers that look truncated -- ones that
                  begin mid-token, which is what a reply cut off by the token
                  budget looks like
    --backend / --llm-model / --retriever   override what the original run used

The file is written atomically and a .bak copy is kept, so an interrupted
retry cannot leave you with a half-written results file.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xenonrag.embed import get_embedder            # noqa: E402
from xenonrag.index import VectorIndex             # noqa: E402
from xenonrag.llm import LLMError, get_backend     # noqa: E402
from xenonrag.prompt import build_prompt           # noqa: E402
from xenonrag.retrieve import build_retriever      # noqa: E402

CITATION = re.compile(r"\[[\w./-]+\.\w+:\d+(?:-\d+)?\]")

# A truncated reply is recognised by how it *starts*, not by its length. The
# fragments observed in practice began mid-token -- "_coincidence",
# "/peaklet_classification_som.py:86-122]." -- because the model's reasoning
# consumed the token budget and only the tail survived. Length alone would
# flag legitimate short answers, of which there are plenty.
FRAGMENT_START = re.compile(r"^[a-z_/)\].,;:]|^\s*[-*]\s*[a-z]")
VERY_SHORT_CHARS = 60


def is_error(row: dict) -> bool:
    return str(row.get("answer", "")).lstrip().startswith("<<ERROR")


def is_fragment(row: dict) -> bool:
    """Does this answer look truncated rather than merely brief?"""
    if is_error(row):
        return False
    text = str(row.get("answer", "")).strip()
    if not text:
        return True
    return bool(FRAGMENT_START.match(text)) or len(text) < VERY_SHORT_CHARS


def score_row(row: dict, text: str, chunks: list[dict]) -> dict:
    """Recompute the derived fields for a replaced answer."""
    cites = CITATION.findall(text)
    paths = {f"{c['repo']}/{c['path']}" for c in chunks}
    grounded = [c for c in cites
                if any(c.strip("[]").rsplit(":", 1)[0] == p for p in paths)]
    return {
        **row,
        "answer": text,
        "n_citations": len(cites),
        "n_citations_grounded": len(grounded),
        "retrieved": [f"{c['repo']}/{c['path']}:{c['start_line']}"
                      for c in chunks],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path)
    ap.add_argument("--index", type=Path, default=Path("build"))
    ap.add_argument("--embed-model", default="bge-small")
    ap.add_argument("--backend", help="defaults to whatever the file records")
    ap.add_argument("--llm-model")
    ap.add_argument("--retriever", help="defaults to whatever the file records")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--also-fragments", "--also-short", dest="also_fragments",
                    action="store_true",
                    help="also retry answers that look truncated (start "
                         "mid-token, or are under 60 characters)")
    ap.add_argument("--limit", type=int,
                    help="stop after this many, to stay inside a quota")
    args = ap.parse_args()

    rows = json.loads(args.answers.read_text())

    todo = [i for i, r in enumerate(rows) if is_error(r)]
    if args.also_fragments:
        todo += [i for i, r in enumerate(rows) if is_fragment(r)]
    todo = sorted(set(todo))
    if args.limit:
        todo = todo[:args.limit]

    print(f"{len(rows)} answers, {len(todo)} to retry")
    for i in todo:
        r = rows[i]
        why = "ERROR" if is_error(r) else f"FRAGMENT({len(r['answer'])})"
        detail = r["answer"][:70].replace("\n", " ")
        print(f"  {why:<9} {r['id']:>6}  {detail}")

    if not todo:
        print("nothing to do")
        return
    if args.dry_run:
        print("\n--dry-run: nothing called")
        return

    # Reuse the original run's settings unless overridden, so a retry does not
    # silently mix two configurations into one results file.
    sample = rows[todo[0]]
    retriever_name = args.retriever or sample.get("retriever") or "dense"
    recorded_model = sample.get("backend") or ""
    backend = args.backend or ("ollama" if recorded_model.startswith("ollama")
                               else "gemini")
    llm_model = args.llm_model or (recorded_model.split("/", 1)[-1]
                                   if recorded_model else None)

    embedder = get_embedder(args.embed_model)
    index = VectorIndex.load(args.index, embedder)
    retriever = build_retriever(retriever_name, index, embedder)
    llm = get_backend(backend, **({"model": llm_model} if llm_model else {}))
    print(f"\nretrying with {retriever.name} + {llm.name}\n")

    shutil.copy(args.answers, args.answers.with_suffix(".json.bak"))

    fixed = failed = 0
    for n, i in enumerate(todo, 1):
        row = rows[i]
        print(f"  [{n}/{len(todo)}] {row['id']}", end=" ", flush=True)
        try:
            chunks = retriever.search(row["question"], k=args.k)
            text = llm.generate(build_prompt(row["question"], chunks))
            rows[i] = score_row(row, text, chunks)
            fixed += 1
            print(f"ok ({len(text)} chars, {rows[i]['n_citations']} citations)")
        except (LLMError, Exception) as exc:            # noqa: BLE001
            rows[i] = {**row, "answer": f"<<ERROR: {exc}>>"}
            failed += 1
            print(f"failed: {str(exc)[:80]}")
            # Quota exhaustion will not clear on the next question; stop rather
            # than burning through the rest of the list producing more errors.
            if any(w in str(exc).lower()
                   for w in ("quota", "resource_exhausted", "429")):
                print("\n  quota exhausted -- stopping here. "
                      "Progress so far is saved; rerun after the reset.")
                break

        tmp = args.answers.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rows, indent=2))
        tmp.replace(args.answers)

    remaining = sum(1 for r in rows if is_error(r))
    n = len(rows)
    cited = sum(1 for r in rows if r.get("n_citations"))
    clean = sum(1 for r in rows if r.get("n_citations")
                and r["n_citations"] == r.get("n_citations_grounded"))
    print(f"\nfixed {fixed}, still failing {failed}, {remaining} errors remain")
    print(f"citations: {cited}/{n} answers cite anything, "
          f"{clean}/{n} cite only retrieved files")
    print(f"wrote {args.answers}  (backup at {args.answers}.bak)")


if __name__ == "__main__":
    main()