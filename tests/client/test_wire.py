import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest

from corfedo import CorfedoError, CorfedoFailure, wire
from corfedo.models import (
    AiRunCompletedEvent,
    AiRunLimits,
    AiRunResult,
    AiToolResult,
    CodeByteRange,
    CodeFileResult,
    CodeSearchPage,
    CompleteCode,
    ConnectionInfo,
    IgnoredOrganizationSelection,
    LookupScopeNames,
    ReadCodeChunks,
    ReadCodeFile,
    RepositoryPage,
    RepositoryRegexSelector,
    ScopeExclusionTotal,
    SearchCode,
    SearchScope,
    SendAiMessage,
    SubmitAiToolResults,
    UnknownCodeSearchResult,
    UnknownIgnoredScopeEntry,
)

REVISION = "0123456789abcdef0123456789abcdef01234567"


def failure(action: Callable[[], Any]) -> CorfedoFailure:
    with pytest.raises(CorfedoError) as raised:
        action()
    return raised.value.failure


def page(identifier: Any, next_cursor: Any) -> str:
    return json.dumps(
        {"repositories": [{"repositoryId": identifier, "name": "github.com/a/b"}], "nextCursor": next_cursor}
    )


class TestDecimalStrings:
    def test_canonical_values_read_as_integers_up_to_the_type_maximum(self) -> None:
        parsed = wire.parse(RepositoryPage, page("9223372036854775807", "opaque"))
        assert parsed.repositories[0].repository_id == 2**63 - 1
        assert parsed.next_cursor == "opaque"
        size = '{"status":"found","repository":"r","path":"p","fileSizeBytes":"18446744073709551615"}'
        assert wire.parse(CodeFileResult, size).file_size_bytes == 2**64 - 1

    @pytest.mark.parametrize(
        "text",
        [page("01", None), page("0", None), page("9223372036854775808", None), page(1, None), page("+1", None)],
        ids=["leading zero", "zero identity", "above Int64", "JSON number", "sign"],
    )
    def test_invalid_values_are_rejected(self, text: str) -> None:
        assert failure(lambda: wire.parse(RepositoryPage, text)) == CorfedoFailure.PROTOCOL_INCOMPATIBLE

    def test_uint64_overflow_is_rejected(self) -> None:
        text = '{"status":"found","repository":"r","path":"p","fileSizeBytes":"18446744073709551616"}'
        assert failure(lambda: wire.parse(CodeFileResult, text)) == CorfedoFailure.PROTOCOL_INCOMPATIBLE

    def test_values_are_written_as_decimal_strings(self) -> None:
        request = ReadCodeChunks(repository="r", path="p", spans=[CodeByteRange(start=0, end=2**64 - 1)])
        assert json.loads(wire.serialize(request))["spans"] == [{"start": "0", "end": "18446744073709551615"}]

    def test_out_of_range_values_are_rejected_on_construction(self) -> None:
        with pytest.raises(ValueError):
            CodeByteRange(start=0, end=2**64)


class TestIntegers:
    @staticmethod
    def file(lines: Any) -> str:
        return json.dumps({"status": "found", "repository": "r", "path": "p", "lines": lines, "lineCount": 4294967295})

    def test_full_uint32_range_is_accepted(self) -> None:
        parsed = wire.parse(CodeFileResult, self.file({"start": 4294967295, "end": 4294967295}))
        assert parsed.lines is not None and parsed.lines.start == 4294967295
        assert parsed.line_count == 4294967295

    @pytest.mark.parametrize(
        "lines",
        [{"start": 4294967296, "end": 1}, {"start": -1, "end": 1}, {"start": 1.5, "end": 1}, {"start": "1", "end": 1}],
    )
    def test_invalid_values_are_rejected(self, lines: Any) -> None:
        assert failure(lambda: wire.parse(CodeFileResult, self.file(lines))) == CorfedoFailure.PROTOCOL_INCOMPATIBLE


class TestRequests:
    def test_unknown_members_are_rejected(self) -> None:
        assert failure(lambda: wire.parse(SearchCode, '{"query":"x","tenant":"t"}')) == CorfedoFailure.INVALID_REQUEST
        text = '{"query":"x","options":{"limit":1}}'
        assert failure(lambda: wire.parse(SearchCode, text)) == CorfedoFailure.INVALID_REQUEST
        with pytest.raises(ValueError):
            SearchCode(query="x", tenant="t")  # pyright: ignore[reportCallIssue]

    def test_defaults_are_written_and_nulls_omitted_in_schema_order(self) -> None:
        search = SearchCode(query="x", continuation=None)
        assert wire.serialize(search) == b'{"query":"x","options":{}}'
        assert wire.serialize(LookupScopeNames()) == b'{"prefix":"","target":"repositories","limit":20}'
        complete = CompleteCode(field="symbol", prefix="Run")
        assert wire.serialize(complete) == b'{"field":"symbol","prefix":"Run","caseSensitive":true}'

    def test_semantic_checks_apply(self) -> None:
        assert failure(lambda: wire.parse(SearchCode, '{"query":" "}')) == CorfedoFailure.INVALID_REQUEST
        short = ReadCodeFile(repository="r", path="p", revision="abc")
        assert failure(lambda: wire.serialize(short)) == CorfedoFailure.INVALID_REQUEST
        empty = wire.parse(ReadCodeFile, '{"repository":"r","path":"p","lines":{"start":5,"end":4}}')
        assert empty.lines is not None and empty.lines.end == 4
        text = '{"repository":"r","path":"p","lines":{"start":5,"end":3}}'
        assert failure(lambda: wire.parse(ReadCodeFile, text)) == CorfedoFailure.INVALID_REQUEST
        regex = SearchCode(query="x", scope=SearchScope(repositories=[RepositoryRegexSelector(pattern=".")]))
        assert failure(lambda: wire.serialize(regex)) == CorfedoFailure.INVALID_REQUEST

    def test_oversized_request_files_are_rejected(self) -> None:
        text = json.dumps({"query": "x" * (256 * 1024)})
        assert failure(lambda: wire.parse(SearchCode, text)) == CorfedoFailure.REQUEST_TOO_LARGE


class TestResponses:
    def test_additive_members_are_ignored_and_defaults_filled(self) -> None:
        parsed = wire.parse(CodeSearchPage, '{"status":"complete","future":{"a":1}}')
        assert parsed.results == []
        assert parsed.result_type == "file"
        assert (parsed.coverage.total, parsed.coverage.unavailable) == (0, 0)

    def test_scope_names_ignored_owners_and_counts_each_left_out_repository_once_per_reason(self) -> None:
        text = json.dumps(
            {
                "status": "complete",
                "scope": {
                    "ignored": [{"kind": "organization", "namespace": "acmee", "excluded": True}],
                    "exclusionTotals": [
                        {"qualifier": "affected_by", "reason": "notAnalysed", "repositories": 1},
                        {"qualifier": "affected_by", "reason": "uncertain", "repositories": 2},
                    ],
                },
            }
        )
        scope = wire.parse(CodeSearchPage, text).scope
        assert scope is not None
        assert scope.ignored == [IgnoredOrganizationSelection(namespace="acmee", excluded=True)]
        assert scope.exclusion_totals == [
            ScopeExclusionTotal(qualifier="affected_by", reason="notAnalysed", repositories=1),
            ScopeExclusionTotal(qualifier="affected_by", reason="uncertain", repositories=2),
        ]

    def test_unknown_labels_and_kinds_are_kept_and_written_back(self) -> None:
        # Responses are open sets: a label or kind this version does not know is read, kept and written back.
        text = (
            '{"status":"degraded","resultType":"commit","results":[{"kind":"commit","sha":"abc","lines":[1,2]}],'
            '"repositories":[{"repositoryId":"2","repository":"github.com/corfedo/other","state":"paused","failure":"quota"}],'
            '"scope":{"ignored":[{"kind":"team","name":"payments","excluded":true}]}}'
        )
        page = wire.parse(CodeSearchPage, text)
        assert (page.status, page.result_type) == ("degraded", "commit")
        result = page.results[0]
        assert isinstance(result, UnknownCodeSearchResult)
        assert result.kind == "commit"
        assert (page.repositories[0].state, page.repositories[0].failure) == ("paused", "quota")
        assert page.scope is not None
        assert isinstance(page.scope.ignored[0], UnknownIgnoredScopeEntry)
        written = json.loads(wire.serialize(page))
        assert written["status"] == "degraded"
        assert written["results"] == [{"kind": "commit", "sha": "abc", "lines": [1, 2]}]
        assert written["scope"]["ignored"] == [{"kind": "team", "name": "payments", "excluded": True}]

    def test_requests_reject_unknown_labels_and_kinds(self) -> None:
        # Requests are closed.
        search = '{"query":"a","scope":{"repositories":[{"kind":"team","name":"x"}]}}'
        assert failure(lambda: wire.parse(SearchCode, search)) == CorfedoFailure.INVALID_REQUEST
        target = '{"prefix":"a","target":"teams"}'
        assert failure(lambda: wire.parse(LookupScopeNames, target)) == CorfedoFailure.INVALID_REQUEST

    def test_additive_members_in_shared_schemas_are_ignored(self) -> None:
        text = '{"status":"found","repository":"r","path":"p","content":"QQ==","bytes":{"start":"0","end":"1","x":1},"fileSizeBytes":"1"}'
        parsed = wire.parse(CodeFileResult, text).bytes
        assert isinstance(parsed, CodeByteRange)
        assert (parsed.start, parsed.end) == (0, 1)

    @pytest.mark.parametrize(
        "text",
        [
            '{"status":1}',
            '{"status":"complete","results":[{"sha":"abc"}]}',
            '{"status":"complete","results":null}',
            '{"status":null}',
            "{}",
            '{"status":"complete","repositories":[null]}',
            b"{\xff}",
            "[]",
        ],
        ids=[
            "enum value that is not a label",
            "union value without its kind",
            "null on a non-nullable member",
            "null on a required member",
            "missing required member",
            "null array item",
            "invalid UTF-8",
            "not an object",
        ],
    )
    def test_invalid_responses_are_rejected(self, text: str | bytes) -> None:
        assert failure(lambda: wire.parse(CodeSearchPage, text)) == CorfedoFailure.PROTOCOL_INCOMPATIBLE

    def test_bytes_are_decoded_and_their_range_validated(self) -> None:
        def file(content: str, end: int) -> str:
            return json.dumps(
                {
                    "status": "found",
                    "repository": "r",
                    "path": "p",
                    "content": content,
                    "bytes": {"start": "0", "end": str(end)},
                    "fileSizeBytes": "9",
                }
            )

        assert wire.parse(CodeFileResult, file("/0E=", 2)).content == b"\xffA"
        assert failure(lambda: wire.parse(CodeFileResult, file("/0E=", 3))) == CorfedoFailure.PROTOCOL_INCOMPATIBLE
        assert failure(lambda: wire.parse(CodeFileResult, file("/0E", 2))) == CorfedoFailure.PROTOCOL_INCOMPATIBLE
        assert failure(lambda: wire.parse(CodeFileResult, file("_0E=", 2))) == CorfedoFailure.PROTOCOL_INCOMPATIBLE

    def test_chunk_highlights_are_validated_against_their_content(self) -> None:
        def search_page(highlight_end: int) -> str:
            chunk = {
                "bytes": {"start": "0", "end": "3"},
                "lines": {"start": 1, "end": 1},
                "content": "Run",
                "highlights": [{"start": "0", "end": str(highlight_end)}],
            }
            result = {
                "kind": "file",
                "repository": "r",
                "repositoryId": "5",
                "path": "p",
                "revision": REVISION,
                "contentMatch": {"chunks": [chunk]},
            }
            return json.dumps({"status": "complete", "results": [result]})

        assert len(wire.parse(CodeSearchPage, search_page(3)).results) == 1
        assert failure(lambda: wire.parse(CodeSearchPage, search_page(4))) == CorfedoFailure.PROTOCOL_INCOMPATIBLE

    def test_connection_expiry_is_utc(self) -> None:
        def info(expires_at: str) -> str:
            return json.dumps(
                {
                    "tenantId": "22222222-2222-2222-2222-222222222222",
                    "actorId": "11111111-1111-1111-1111-111111111111",
                    "clientConnectionId": "33333333-3333-3333-3333-333333333333",
                    "clientId": "c",
                    "resource": "https://acme.corfedo.example/resource",
                    "kind": "apiKey",
                    "actorKind": "serviceAccount",
                    "dpopBound": True,
                    "permissions": {"repository": [], "tenant": []},
                    "repositorySelection": {"mode": "all", "count": 0},
                    "expiresAt": expires_at,
                }
            )

        parsed = wire.parse(ConnectionInfo, info("2026-10-18T12:00:00Z"))
        assert parsed.expires_at == datetime(2026, 10, 18, 12, tzinfo=UTC)
        offset = info("2026-10-18T12:00:00+02:00")
        assert failure(lambda: wire.parse(ConnectionInfo, offset)) == CorfedoFailure.PROTOCOL_INCOMPATIBLE


def usage(amount: Any = "0.0025") -> dict[str, Any]:
    return {
        "inputTokens": "10",
        "outputTokens": "2",
        "cachedInputTokens": "0",
        "modelCalls": 1,
        "cost": {"amount": amount, "currency": "USD", "reported": 0.0025, "estimated": 0},
    }


class TestAiModels:
    def completed(self, **members: Any) -> str:
        event = {"type": "run.completed", "sequence": "7", "outcome": "completed", "citations": {}, "usage": usage()}
        return json.dumps({**event, **members})

    def test_decimal_amounts_read_from_numbers_and_decimal_strings(self) -> None:
        cost = wire.parse(AiRunCompletedEvent, self.completed()).usage.cost
        assert (cost.amount, cost.reported, cost.estimated) == (0.0025, 0.0025, 0.0)
        text = self.completed(usage=usage("1e3"))
        assert failure(lambda: wire.parse(AiRunCompletedEvent, text)) == CorfedoFailure.PROTOCOL_INCOMPATIBLE

    def test_answers_and_citation_maps_keep_json_values(self) -> None:
        citation = {"kind": "file", "repository": {"id": "42", "name": "github.com/a/b"}, "path": "src/lib.rs"}
        parsed = wire.parse(
            AiRunCompletedEvent, self.completed(answer={"items": [1, 2.5, None, "x"]}, citations={"c1": citation})
        )
        assert parsed.answer == {"items": [1, 2.5, None, "x"]}
        assert (repository := parsed.citations["c1"].repository) is not None and repository.id == 42
        assert failure(lambda: wire.parse(AiRunCompletedEvent, self.completed(type="run.snapshot"))) == (
            CorfedoFailure.PROTOCOL_INCOMPATIBLE
        )

    def test_requests_write_json_values_and_decimal_limits(self) -> None:
        message = SendAiMessage(
            client_message_id=UUID("11111111-1111-1111-1111-111111111111"),
            text="How?",
            limits=AiRunLimits(cost_cap=0.5),
            output_schema={"type": "object", "properties": {"n": {"type": "integer"}}},
        )
        assert json.loads(wire.serialize(message)) == {
            "clientMessageId": "11111111-1111-1111-1111-111111111111",
            "text": "How?",
            "limits": {"costCap": 0.5},
            "outputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}},
        }
        results = SubmitAiToolResults(
            after=3, results=[AiToolResult(call_id=UUID(int=5), output={"rows": [1]}, error=None)]
        )
        assert json.loads(wire.serialize(results))["results"][0]["output"] == {"rows": [1]}

    def test_run_results_without_an_answer_read_as_none(self) -> None:
        run = "6f1c2f8e-3b9a-4c1e-9a77-0d2a3b4c5d6e"
        text = json.dumps(
            {"runId": run, "conversationId": run, "status": "running", "requiredCalls": [], "sequence": "3"}
        )
        parsed = wire.parse(AiRunResult, text)
        assert (parsed.answer, parsed.sequence, parsed.citations) == (None, 3, None)
