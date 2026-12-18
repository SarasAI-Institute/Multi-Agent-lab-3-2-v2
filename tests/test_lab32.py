"""
tests/test_lab32.py
===================
Black-box test suite for Lab 3.2.

All tests run without making live LLM calls or spawning the MCP server
subprocess. LLM responses are mocked; MCP calls are mocked at the
Client (MCP Python SDK v2) using the same pattern established in Lab 3.1.

Run normally (no live calls):
    pytest

Run with live LLM + MCP:
    pytest --run-llm
"""

import pathlib
import sys
from contextlib import asynccontextmanager
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

LAB_ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(LAB_ROOT))

WORD_COUNTER_CODE = (LAB_ROOT / "project_files" / "word_counter.py").read_text()

# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_mcp_content(text: str) -> MagicMock:
    content = MagicMock()
    content.text = text
    return content


def _make_mcp_call_result(text: str) -> MagicMock:
    result = MagicMock()
    result.content = [_make_mcp_content(text)]
    return result


def _make_mock_client(file_content: str) -> AsyncMock:
    client = AsyncMock()
    client.protocol_version = "2026-07-28"
    client.call_tool = AsyncMock(return_value=_make_mcp_call_result(file_content))
    return client


def _make_transport_patches(file_content: str):
    """Patch the SDK v2 Client so no subprocess is spawned.

    Returns (patch, seen, mock_client); `seen` records what Client() was
    constructed with.
    """
    mock_client = _make_mock_client(file_content)
    seen = {}

    class _FakeClient:
        def __init__(self_inner, target, **kwargs):
            seen["target"] = target
        async def __aenter__(self_inner):
            return mock_client
        async def __aexit__(self_inner, *a):
            return False

    return patch("qa_agent.Client", _FakeClient), seen, mock_client


def _make_issue(severity: str, location: str, description: str):
    """Build a mock Issue object."""
    issue = MagicMock()
    issue.severity = severity
    issue.location = location
    issue.description = description
    return issue


def _make_issue_list(issues: list, approved: bool):
    """Build a mock IssueList object."""
    il = MagicMock()
    il.issues = issues
    il.approved = approved
    return il


def _mock_llm_response(issue_list):
    """Patch _get_client so no real OpenAI call is made.

    Patches at the client level rather than _review_code so that
    _review_code itself is exercised (schema parsing, prompt assembly).
    For tests that want to skip _review_code entirely, use
    patch("qa_agent._review_code", ...) directly.
    """
    mock_parsed = issue_list
    mock_choice = MagicMock()
    mock_choice.message.parsed = mock_parsed
    mock_completion = MagicMock()
    mock_completion.choices = [mock_choice]

    mock_parse = AsyncMock(return_value=mock_completion)

    mock_client = MagicMock()
    mock_client.chat.completions.parse = mock_parse

    return patch("qa_agent._get_client", return_value=mock_client)


# ---------------------------------------------------------------------------
# Realistic mock LLM response — mirrors what a good QA agent should find
# ---------------------------------------------------------------------------

MOCK_ISSUES = [
    _make_issue("High",   "count_words(), for loop",      "Words are not lowercased before counting — 'The' and 'the' are treated as different words, contradicting the docstring."),
    _make_issue("High",   "count_words(), for loop",      "Punctuation is not stripped — 'mat.' and 'mat' are counted separately, contradicting the docstring."),
    _make_issue("Medium", "top_n_words(), sorted() call", "sorted() is ascending by default; the function returns the least frequent words instead of the most frequent. Add reverse=True."),
    _make_issue("Low",    "top_n_words() signature",      "Missing type annotations on parameters and return type."),
]

MOCK_ISSUE_LIST_WITH_HIGH   = _make_issue_list(MOCK_ISSUES, approved=False)
MOCK_ISSUE_LIST_NO_HIGH     = _make_issue_list(
    [_make_issue("Low", "top_n_words() signature", "Missing type annotations.")],
    approved=True,
)
MOCK_ISSUE_LIST_EMPTY       = _make_issue_list([], approved=True)


# ---------------------------------------------------------------------------
# Tests: data models (Issue and IssueList)
# ---------------------------------------------------------------------------

class TestIssueModel:
    def test_issue_can_be_instantiated(self):
        from qa_agent import Issue
        issue = Issue(severity="High", location="count_words()", description="Bug here")
        assert issue.severity == "High"
        assert issue.location == "count_words()"

    def test_issue_severity_must_be_valid(self):
        from qa_agent import Issue
        import pydantic
        with pytest.raises((pydantic.ValidationError, ValueError)):
            Issue(severity="Critical", location="x", description="y")

    def test_issue_has_all_required_fields(self):
        from qa_agent import Issue
        import pydantic
        with pytest.raises((pydantic.ValidationError, ValueError)):
            Issue(severity="High", location="x")  # missing description


class TestIssueListModel:
    def test_issue_list_can_be_instantiated(self):
        from qa_agent import Issue, IssueList
        il = IssueList(
            issues=[Issue(severity="Low", location="x", description="y")],
            approved=True,
        )
        assert len(il.issues) == 1
        assert il.approved is True

    def test_approved_forced_false_when_high_severity_present(self):
        """approved must be False whenever a High-severity issue exists."""
        from qa_agent import Issue, IssueList
        il = IssueList(
            issues=[Issue(severity="High", location="x", description="logic error")],
            approved=True,   # LLM mistakenly set this to True
        )
        assert il.approved is False, (
            "IssueList.approved must be False when a High-severity issue is present, "
            "regardless of what the LLM returned."
        )

    def test_approved_true_when_no_high_severity(self):
        from qa_agent import Issue, IssueList
        il = IssueList(
            issues=[Issue(severity="Low", location="x", description="style")],
            approved=True,
        )
        assert il.approved is True

    def test_approved_true_when_no_issues(self):
        from qa_agent import IssueList
        il = IssueList(issues=[], approved=True)
        assert il.approved is True


# ---------------------------------------------------------------------------
# Tests: _read_file_via_mcp
# ---------------------------------------------------------------------------

class TestReadFileViaMcp:
    async def test_returns_string(self):
        from qa_agent import _read_file_via_mcp
        p, _, _ = _make_transport_patches(WORD_COUNTER_CODE)
        with p:
            result = await _read_file_via_mcp("mcp_server.py", "word_counter.py")
        assert isinstance(result, str)

    async def test_returns_file_contents(self):
        from qa_agent import _read_file_via_mcp
        p, _, _ = _make_transport_patches(WORD_COUNTER_CODE)
        with p:
            result = await _read_file_via_mcp("mcp_server.py", "word_counter.py")
        assert "def count_words" in result

    async def test_calls_read_file_tool(self):
        from qa_agent import _read_file_via_mcp
        p, _, mock_client = _make_transport_patches(WORD_COUNTER_CODE)
        with p:
            await _read_file_via_mcp("mcp_server.py", "word_counter.py")
        mock_client.call_tool.assert_called_once()
        call_args = mock_client.call_tool.call_args
        assert call_args[0][0] == "read_file", "Must call the 'read_file' tool"

    async def test_passes_correct_filename(self):
        from qa_agent import _read_file_via_mcp
        p, _, mock_client = _make_transport_patches(WORD_COUNTER_CODE)
        with p:
            await _read_file_via_mcp("mcp_server.py", "word_counter.py")
        call_args = mock_client.call_tool.call_args
        assert call_args[0][1].get("path") == "word_counter.py"

    async def test_launches_server_over_stdio(self):
        """The QA agent launches the Lab 3.1 server as a stdio subprocess."""
        from mcp import StdioServerParameters
        from qa_agent import _read_file_via_mcp
        p, seen, _ = _make_transport_patches(WORD_COUNTER_CODE)
        with p:
            await _read_file_via_mcp("mcp_server.py", "word_counter.py")
        assert isinstance(seen["target"], StdioServerParameters)
        assert "mcp_server.py" in seen["target"].args

    async def test_does_not_call_initialize(self):
        """MCP 2026-07-28 is stateless: there is no initialize handshake to call."""
        from qa_agent import _read_file_via_mcp
        p, _, mock_client = _make_transport_patches(WORD_COUNTER_CODE)
        with p:
            await _read_file_via_mcp("mcp_server.py", "word_counter.py")
        mock_client.initialize.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: _review_code
# ---------------------------------------------------------------------------

class TestReviewCode:
    async def test_returns_issue_list_type(self):
        from qa_agent import _review_code, IssueList
        with _mock_llm_response(MOCK_ISSUE_LIST_WITH_HIGH):
            result = await _review_code(WORD_COUNTER_CODE)
        # Result should be an IssueList (or mock with same interface)
        assert hasattr(result, "issues")
        assert hasattr(result, "approved")

    async def test_result_has_issues_list(self):
        from qa_agent import _review_code
        with _mock_llm_response(MOCK_ISSUE_LIST_WITH_HIGH):
            result = await _review_code(WORD_COUNTER_CODE)
        assert isinstance(result.issues, list)

    async def test_not_approved_when_high_issues_present(self):
        from qa_agent import _review_code
        with _mock_llm_response(MOCK_ISSUE_LIST_WITH_HIGH):
            result = await _review_code(WORD_COUNTER_CODE)
        assert result.approved is False

    async def test_approved_when_no_high_issues(self):
        from qa_agent import _review_code
        with _mock_llm_response(MOCK_ISSUE_LIST_NO_HIGH):
            result = await _review_code(WORD_COUNTER_CODE)
        assert result.approved is True


# ---------------------------------------------------------------------------
# Tests: run_qa_agent (integration — both helpers mocked)
# ---------------------------------------------------------------------------

class TestRunQaAgent:
    async def test_returns_issue_list(self):
        from qa_agent import run_qa_agent
        p, _, _ = _make_transport_patches(WORD_COUNTER_CODE)
        with p, _mock_llm_response(MOCK_ISSUE_LIST_WITH_HIGH):
            result = await run_qa_agent()
        assert hasattr(result, "issues")
        assert hasattr(result, "approved")

    async def test_reads_file_before_reviewing(self):
        """run_qa_agent must call _read_file_via_mcp before _review_code."""
        from qa_agent import run_qa_agent
        call_order = []

        async def fake_read(server, filename):
            call_order.append("read")
            return WORD_COUNTER_CODE

        async def fake_review(code):
            call_order.append("review")
            return MOCK_ISSUE_LIST_WITH_HIGH

        with patch("qa_agent._read_file_via_mcp", fake_read), \
             patch("qa_agent._review_code", fake_review):
            await run_qa_agent()

        assert call_order == ["read", "review"], (
            "run_qa_agent must call _read_file_via_mcp first, then _review_code"
        )

    async def test_passes_file_contents_to_review(self):
        """The code passed to _review_code must be what the MCP server returned."""
        from qa_agent import run_qa_agent
        received_code = []

        async def fake_read(server, filename):
            return WORD_COUNTER_CODE

        async def fake_review(code):
            received_code.append(code)
            return MOCK_ISSUE_LIST_WITH_HIGH

        with patch("qa_agent._read_file_via_mcp", fake_read), \
             patch("qa_agent._review_code", fake_review):
            await run_qa_agent()

        assert received_code[0] == WORD_COUNTER_CODE, (
            "_review_code must receive the exact content returned by _read_file_via_mcp"
        )

    async def test_not_approved_with_buggy_file(self):
        from qa_agent import run_qa_agent
        p, _, _ = _make_transport_patches(WORD_COUNTER_CODE)
        with p, _mock_llm_response(MOCK_ISSUE_LIST_WITH_HIGH):
            result = await run_qa_agent()
        assert result.approved is False, (
            "word_counter.py has High-severity bugs — QA agent must not approve it"
        )

    async def test_issue_severities_are_valid(self):
        from qa_agent import run_qa_agent
        p, _, _ = _make_transport_patches(WORD_COUNTER_CODE)
        with p, _mock_llm_response(MOCK_ISSUE_LIST_WITH_HIGH):
            result = await run_qa_agent()
        for issue in result.issues:
            assert issue.severity in ("High", "Medium", "Low"), (
                f"Invalid severity '{issue.severity}' — must be High, Medium, or Low"
            )


# ---------------------------------------------------------------------------
# Live end-to-end test (opt-in only)
# ---------------------------------------------------------------------------

@pytest.mark.llm
async def test_live_qa_finds_high_severity_bugs():
    """Live test: QA agent must flag the planted High-severity bugs.

    Run with:  pytest --run-llm
    Requires:  OPENROUTER_API_KEY, Lab 3.1 mcp_server.py on the expected path.
    """
    from qa_agent import run_qa_agent

    result = await run_qa_agent()

    # Must not approve — word_counter.py has High-severity bugs
    assert result.approved is False, "QA agent must not approve buggy code"

    # Must find at least the two High-severity bugs
    high_issues = [i for i in result.issues if i.severity == "High"]
    assert len(high_issues) >= 2, (
        f"Expected at least 2 High-severity issues, found {len(high_issues)}. "
        f"The planted bugs are: (1) no lowercasing, (2) no punctuation stripping."
    )

    # Descriptions must mention the actual problems
    all_descriptions = " ".join(i.description.lower() for i in high_issues)
    assert any(
        kw in all_descriptions for kw in ["lower", "case", "capitaliz"]
    ), "At least one High issue must reference the case-sensitivity bug"

    assert any(
        kw in all_descriptions for kw in ["punctuation", "strip", "comma", "period"]
    ), "At least one High issue must reference the punctuation-stripping bug"
