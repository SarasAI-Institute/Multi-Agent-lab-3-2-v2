"""
Lab 3.2 — main.py
=================
Entry point. Runs the QA agent against word_counter.py.

Usage
-----
    python main.py
"""

import asyncio
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from qa_agent import run_qa_agent


async def main() -> None:
    print("=" * 50)
    print("Lab 3.2 — QA Agent")
    print("=" * 50)
    print("Reading word_counter.py via MCP server...")
    print("Sending to LLM for structured review...\n")

    result = await run_qa_agent()

    print(f"Approved: {result.approved}")
    print(f"Total issues: {len(result.issues)}")

    by_severity = {"High": [], "Medium": [], "Low": []}
    for issue in result.issues:
        by_severity[issue.severity].append(issue)

    for severity in ["High", "Medium", "Low"]:
        issues = by_severity[severity]
        if issues:
            print(f"\n{severity} ({len(issues)})")
            for issue in issues:
                print(f"  • {issue.location}")
                print(f"    {issue.description}")

    print("\n" + "=" * 50)
    verdict = "APPROVED" if result.approved else "NEEDS FIXES"
    print(f"Verdict: {verdict}")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())
