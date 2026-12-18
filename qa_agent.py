"""
Lab 3.2 — qa_agent.py
======================
Your task: implement a QA agent that reads a Python file via the MCP server
from Lab 3.1, reviews it with an LLM, and returns a structured IssueList.

Architecture reminder
---------------------
The MCP server (mcp_server.py from Lab 3.1) is the shared file layer.
The QA agent connects to it as a client and calls read_file -- it does NOT
import the file directly. This is the same pattern from mcp_client.py in
Lab 3.1, now applied to a real agent.

What to implement
-----------------
1. Issue      -- Pydantic model for a single code issue
2. IssueList  -- Pydantic model for structured review output
3. _read_file_via_mcp(server_script_path, filename) -- read via MCP
4. _review_code(code) -- LLM review returning IssueList
5. run_qa_agent(server_script_path, filename) -- orchestrate 3 and 4

The agent flow
--------------
    MCP server (Lab 3.1)
          |  read_file via MCP
          v
    QA agent reads file contents
          |  sends to LLM with review prompt
          v
    LLM returns structured issue list
          |  parsed into IssueList
          v
    approved = True only if no High-severity issues

Severity levels
---------------
    "High"   -- logic errors, incorrect output, crashes
    "Medium" -- edge cases not handled, wrong algorithm behaviour
    "Low"    -- style issues, missing type annotations, docstring gaps

Issue schema (each issue must have all three fields)
-----------------------------------------------------
    severity:    Literal["High", "Medium", "Low"]
    location:    str  -- function name or line description
    description: str  -- specific, actionable description of the problem

IssueList schema
----------------
    issues:   list[Issue]
    approved: bool  -- True only if len(High-severity issues) == 0
                      Use a model_validator to enforce this invariant.

Do NOT change _get_client(), MODEL, LAB31_SERVER, or _main().
"""

import asyncio
import os
from dotenv import load_dotenv
load_dotenv()
import pathlib
import sys
from typing import Literal

from mcp import Client, StdioServerParameters
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# OpenRouter-routed OpenAI client -- do not change
# ---------------------------------------------------------------------------
_client: AsyncOpenAI | None = None
MODEL = "openai/gpt-6-luna"


def _get_client() -> AsyncOpenAI:
    """Lazy-initialised client -- avoids import-time errors in tests."""
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=os.environ.get("OPENROUTER_API_KEY", "test-key"),
            base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        )
    return _client


# ---------------------------------------------------------------------------
# MCP server path -- points to Lab 3.1
# ---------------------------------------------------------------------------
LAB31_SERVER = str(pathlib.Path(__file__).parent / "mcp_server.py")

# ---------------------------------------------------------------------------
# TODO 1 -- Define the Issue Pydantic model
# ---------------------------------------------------------------------------
# class Issue(BaseModel):
#     severity:    Literal["High", "Medium", "Low"]
#     location:    str
#     description: str
raise NotImplementedError("TODO 1: Define the Issue model.")


# ---------------------------------------------------------------------------
# TODO 2 -- Define the IssueList Pydantic model
# ---------------------------------------------------------------------------
# class IssueList(BaseModel):
#     issues:   list[Issue]
#     approved: bool
#
# Add a @model_validator(mode="after") that sets approved=False whenever
# any issue has severity == "High", regardless of what the LLM returned.
raise NotImplementedError("TODO 2: Define the IssueList model.")


# ---------------------------------------------------------------------------
# TODO 3 -- Implement _read_file_via_mcp
# ---------------------------------------------------------------------------
async def _read_file_via_mcp(server_script_path: str, filename: str) -> str:
    """Read a file from the Lab 3.1 MCP server and return its contents.

    Parameters
    ----------
    server_script_path:
        Absolute path to mcp_server.py from Lab 3.1.
    filename:
        Relative filename inside project_files/, e.g. "word_counter.py".

    Returns
    -------
    str
        File contents as returned by the MCP server.

    Implementation notes
    --------------------
    Use the same pattern from Lab 3.1 mcp_client.py:
        params = StdioServerParameters(command=sys.executable, args=[server_script_path])
        async with Client(params) as client:      # SDK v2, MCP 2026-07-28
            result = await client.call_tool("read_file", {"path": filename})
            return result.content[0].text
    No session.initialize(): the 2026-07-28 protocol is stateless.
    """
    raise NotImplementedError("TODO 3: Implement _read_file_via_mcp.")


# ---------------------------------------------------------------------------
# TODO 4 -- Implement _review_code
# ---------------------------------------------------------------------------
async def _review_code(code: str) -> "IssueList":
    """Send code to the LLM for structured review and return an IssueList.

    Parameters
    ----------
    code:
        Python source code to review.

    Returns
    -------
    IssueList
        Structured list of issues with severities and approved flag.

    Implementation notes
    --------------------
    Write a REVIEW_PROMPT that instructs the LLM to:
        - Find every bug, style issue, and missing edge case
        - Assign severity: High / Medium / Low
        - Give the location (function name and brief description)
        - Set approved=True only if there are zero High-severity issues

    Use structured output:
        response = await _get_client().chat.completions.parse(
            model=MODEL,
            messages=[{"role": "user", "content": REVIEW_PROMPT.format(code=code)}],
            response_format=IssueList,
        )
        return response.choices[0].message.parsed
    """
    raise NotImplementedError("TODO 4: Implement _review_code.")


# ---------------------------------------------------------------------------
# TODO 5 -- Implement run_qa_agent
# ---------------------------------------------------------------------------
async def run_qa_agent(
    server_script_path: str = LAB31_SERVER,
    filename: str = "word_counter.py",
) -> "IssueList":
    """Orchestrate the QA agent: read file via MCP, review with LLM.

    Parameters
    ----------
    server_script_path:
        Path to mcp_server.py from Lab 3.1.
    filename:
        File inside project_files/ to review.

    Returns
    -------
    IssueList
        Structured review result.

    Implementation notes
    --------------------
    1. Call _read_file_via_mcp(server_script_path, filename).
    2. Call _review_code(code).
    3. Return the IssueList.
    """
    raise NotImplementedError("TODO 5: Implement run_qa_agent.")


# ---------------------------------------------------------------------------
# Entry point -- do not modify
# ---------------------------------------------------------------------------
async def _main() -> None:
    print("QA Agent reviewing: word_counter.py\n")
    result = await run_qa_agent()
    print(f"Approved: {result.approved}")
    print(f"Issues found: {len(result.issues)}\n")
    for issue in result.issues:
        print(f"  [{issue.severity}] {issue.location}")
        print(f"    {issue.description}\n")


if __name__ == "__main__":
    asyncio.run(_main())
