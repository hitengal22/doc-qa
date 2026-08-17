from __future__ import annotations

import argparse

from .agent import answer_question


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask a question of your documents.")
    ap.add_argument("question", help="the question to answer")
    ap.add_argument("--docs", nargs="*", default=None,
                    help="optional document ids to restrict the search to")
    args = ap.parse_args()

    ans = answer_question(args.question, document_ids=args.docs)

    print("\n=== Answer ===")
    print(ans.text)
    print(f"\n=== Sources ({len(ans.sources)}) | {ans.iterations} search round(s) ===")
    for s in ans.sources:
        loc = []
        if s.section:
            loc.append(s.section)
        if s.page is not None:
            loc.append(f"page {s.page}")
        loc_str = f" ({', '.join(loc)})" if loc else ""
        print(f"[{s.marker}] {s.document_id}{loc_str}")


if __name__ == "__main__":
    main()