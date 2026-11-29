import json
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest

from corfedo import CorfedoError, CorfedoFailure
from corfedo.models import (
    CompletePackages,
    GetPackageUsage,
    GetSecurityFinding,
    ListAdvisories,
    ListDependencies,
    ListPackageFindings,
    ListPackageUses,
    ListSecurityFindings,
)
from corfedo.operations import DependencyText, SecurityFindingText

from .fixtures import Script, failure, response, scripted_client

HOST = "acme.corfedo.example"
HEADING: dict[str, Any] = {
    "advisoryId": "GHSA-6q48-6c7w-9gw2",
    "severity": "critical",
    "classification": "vulnerability",
}
FINDING: dict[str, Any] = {
    "findingId": "193",
    "repository": "acme/api",
    "advisory": HEADING,
    "ecosystem": "pypi",
    "package": "certifi",
    "origin": "installed",
    "version": "2026.10.18",
    "manifestPath": "uv.lock",
    "severity": "critical",
    "fixedVersions": ["2026.10.19"],
    "state": "open",
    "firstDetectedAt": "2026-10-26T16:50:11Z",
}
COVERAGE: dict[str, Any] = {
    "analysed": 3,
    "notAnalysed": [{"state": "failed", "repositories": 1}],
    "gaps": [{"ecosystem": "pypi", "kind": "manifestsWithoutLockfile", "files": 2, "repositories": 1}],
    "transitiveNotRecorded": [],
}
DEPENDENCY: dict[str, Any] = {
    "ecosystem": "pypi",
    "name": "certifi",
    "canonicalName": "certifi",
    "origin": "installed",
    "version": "2026.10.18",
    "directness": "transitive",
    "files": [{"path": "uv.lock", "kind": "lockfile", "uses": [{"contexts": []}]}],
}


def text(body: str, coverage: str | None = None, content_type: str = "text/plain; charset=utf-8") -> httpx2.Response:
    headers = {"Content-Type": content_type}
    if coverage is not None:
        headers["X-Corfedo-Coverage"] = coverage
    return response(raw=body.encode(), headers=headers)


def uses(revision: str, cursor: str | None) -> dict[str, Any]:
    use: dict[str, Any] = {
        "repository": "acme/api",
        "directness": "direct",
        "origin": "installed",
        "version": "1.0",
        "files": [{"path": "uv.lock", "kind": "lockfile", "uses": [{"contexts": []}]}],
    }
    return {"uses": [use], "total": 2, "revision": revision, "nextCursor": cursor}


async def test_reads_use_their_routes_and_the_server_default_limits() -> None:
    script = Script()
    script.route(
        "POST",
        HOST,
        "/api/v1/dependencies",
        lambda _: response(
            {"repository": "github.com/acme/api", "state": "partial", "gaps": [], "dependencies": [DEPENDENCY]}
        ),
    )
    script.route(
        "POST",
        HOST,
        "/api/v1/packages/complete",
        lambda _: response({"packages": [], "hasMore": False, "coverage": COVERAGE}),
    )
    usage: dict[str, Any] = {
        "canonicalName": "certifi",
        "versions": [],
        "usingRepositories": 0,
        "declaredOnlyRepositories": 0,
        "coverage": COVERAGE,
    }
    script.route(
        "POST",
        HOST,
        "/api/v1/packages/usage",
        lambda _: response({**usage, "advisoriesSupported": True, "revision": "r1"}),
    )
    script.route("POST", HOST, "/api/v1/packages/uses", lambda _: response(uses("r1", None)))
    script.route(
        "POST",
        HOST,
        "/api/v1/security/findings",
        lambda _: response({"findings": [FINDING], "total": 1, "totalCapped": False}),
    )
    detail: dict[str, Any] = {
        "finding": FINDING,
        "matchKind": "listedVersion",
        "lastSeenAt": "2026-10-26T16:50:11Z",
        "coverageState": "scanned",
        "matches": [],
        "instances": [],
        "declarations": [],
        "relatedFindings": [],
    }
    script.route("POST", HOST, "/api/v1/security/finding", lambda _: response(detail))
    script.route("POST", HOST, "/api/v1/security/package-findings", lambda _: response({"versions": []}))
    script.route(
        "POST",
        HOST,
        "/api/v1/security/advisories",
        lambda _: response({"advisories": [], "total": 0, "totalCapped": False}),
    )
    advisory: dict[str, Any] = {
        "heading": HEADING,
        "aliases": [],
        "records": [],
        "affectedPackages": [],
        "affectedInWorkspace": [],
        "affectedTruncated": False,
        "weaknesses": [],
    }
    script.route("GET", HOST, "/api/v1/security/advisories/GHSA-6q48-6c7w-9gw2", lambda _: response(advisory))
    script.route("GET", HOST, "/api/v1/security/advisories/a/b", lambda _: response(advisory))
    async with scripted_client(script) as client:
        page = await client.dependencies.list(ListDependencies(repository="acme/api"))
        assert (page.state, page.dependencies[0].files[0].kind) == ("partial", "lockfile")
        await client.packages.complete(CompletePackages(ecosystem="nuget", name="Npgsql", version_prefix=""))
        package_usage = await client.packages.get_usage(GetPackageUsage(ecosystem="pypi", name="certifi"))
        assert (
            package_usage.revision,
            package_usage.coverage.analysed,
            package_usage.coverage.not_analysed[0].state,
        ) == ("r1", 3, "failed")
        assert (package_usage.coverage.gaps[0].kind, package_usage.coverage.gaps[0].files) == (
            "manifestsWithoutLockfile",
            2,
        )
        await client.packages.list_uses(ListPackageUses(ecosystem="pypi", name="certifi"))
        (finding,) = (await client.security.list_findings(ListSecurityFindings())).findings
        assert (finding.finding_id, finding.fixed_versions) == ("193", ["2026.10.19"])
        read = await client.security.get_finding(GetSecurityFinding(repository="acme/api", finding_id="193"))
        assert read.coverage_state == "scanned"
        await client.security.list_package_findings(ListPackageFindings(ecosystem="pypi", name="certifi"))
        await client.security.list_advisories(ListAdvisories(affected_only=True))
        assert (await client.security.get_advisory("GHSA-6q48-6c7w-9gw2")).heading.advisory_id == "GHSA-6q48-6c7w-9gw2"
        # An ID is one path segment.
        await client.security.get_advisory("a/b")
    bodies = [json.loads(r.content) if r.content else None for r in script.requests]
    assert bodies[:8] == [
        {"repository": "acme/api", "vulnerable": False, "limit": 50},
        {"ecosystem": "nuget", "name": "Npgsql", "versionPrefix": "", "limit": 10},
        {"ecosystem": "pypi", "name": "certifi"},
        {"ecosystem": "pypi", "name": "certifi", "limit": 50},
        {"states": [], "severities": [], "classifications": [], "sort": "severity", "limit": 50},
        {"repository": "acme/api", "findingId": "193"},
        {"ecosystem": "pypi", "name": "certifi"},
        {"severities": [], "affectedOnly": True, "limit": 50},
    ]
    assert str(script.requests[-1].url.raw_path, "ascii") == "/api/v1/security/advisories/a%2Fb"


async def test_text_forms_ask_for_text_and_carry_the_coverage_header() -> None:
    script = Script()
    script.route(
        "POST", HOST, "/api/v1/dependencies", lambda _: text("## acme/api\ndependencies: partial\n", "partial")
    )
    script.route(
        "POST", HOST, "/api/v1/security/finding", lambda _: text("finding 193 GHSA-6q48-6c7w-9gw2\n", "failed")
    )
    script.route("POST", HOST, "/api/v1/packages/complete", lambda _: text("nuget/npgsql (Npgsql)\n"))
    script.route("POST", HOST, "/api/v1/packages/uses", lambda _: text("rows: 2\n"))
    script.route("POST", HOST, "/api/v1/security/findings", lambda _: text("GHSA-6q48-6c7w-9gw2 critical open\n"))
    script.route("POST", HOST, "/api/v1/security/advisories", lambda _: text("advisories ✓\n"))
    script.route("GET", HOST, "/api/v1/security/advisories/CVE-2026-1234", lambda _: text("CVE-2026-1234 high\n"))
    async with scripted_client(script) as client:
        listed = await client.dependencies.list_text(ListDependencies(repository="acme/api"))
        assert listed == DependencyText("## acme/api\ndependencies: partial\n", "partial")
        finding = await client.security.get_finding_text(GetSecurityFinding(repository="acme/api", finding_id="193"))
        assert finding == SecurityFindingText("finding 193 GHSA-6q48-6c7w-9gw2\n", "failed")
        assert await client.packages.complete_text(CompletePackages(prefix="Npg")) == "nuget/npgsql (Npgsql)\n"
        uses_request = ListPackageUses(ecosystem="pypi", name="certifi")
        assert await client.packages.list_uses_text(uses_request) == "rows: 2\n"
        assert await client.security.list_findings_text(ListSecurityFindings()) == "GHSA-6q48-6c7w-9gw2 critical open\n"
        assert await client.security.list_advisories_text(ListAdvisories()) == "advisories ✓\n"
        assert await client.security.get_advisory_text("CVE-2026-1234") == "CVE-2026-1234 high\n"
    assert {r.headers["Accept"] for r in script.requests} == {"text/plain"}


@pytest.mark.parametrize(
    "answer",
    [
        text("dependencies\n"),
        text("dependencies\n", "some day"),
        text("dependencies\n", "partial", "text/plain; charset=iso-8859-1"),
        response(raw=b"\xff\n", headers={"Content-Type": "text/plain", "X-Corfedo-Coverage": "partial"}),
        response({"repository": "github.com/acme/api", "state": "partial", "gaps": [], "dependencies": []}),
    ],
)
async def test_text_without_a_coverage_label_or_utf8_text_is_a_protocol_mismatch(answer: httpx2.Response) -> None:
    script = Script()
    script.route("POST", HOST, "/api/v1/dependencies", lambda _: answer)
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as error:
            await client.dependencies.list_text(ListDependencies(repository="acme/api"))
    assert error.value.failure is CorfedoFailure.PROTOCOL_INCOMPATIBLE


async def test_text_failures_stay_typed() -> None:
    script = Script()
    scope = "corfedo:repositories:security:read"
    script.route("POST", HOST, "/api/v1/security/findings", lambda _: failure("missing_scope", 403, scope=scope))
    script.route("GET", HOST, "/api/v1/security/advisories/GHSA-0000", lambda _: failure("not_found", 404))
    async with scripted_client(script) as client:
        with pytest.raises(CorfedoError) as missing:
            await client.security.list_findings_text(ListSecurityFindings())
        assert (missing.value.failure, missing.value.scope) == (CorfedoFailure.ACCESS_DENIED, scope)
        with pytest.raises(CorfedoError) as unknown:
            await client.security.get_advisory_text("GHSA-0000")
        assert unknown.value.failure is CorfedoFailure.REFERENCE_UNAVAILABLE


async def test_a_dependency_row_holds_its_uses_by_file_and_pages_count_rows() -> None:
    row: dict[str, Any] = {
        **DEPENDENCY,
        "files": [
            {
                "path": "src/Api/packages.lock.json",
                "kind": "lockfile",
                "uses": [{"location": "L12", "contexts": ["net10.0"]}, {"location": "L40", "contexts": []}],
            },
            {"path": "uv.lock", "kind": "lockfile", "uses": [{"contexts": []}]},
        ],
    }
    pages: Iterator[dict[str, Any]] = iter(
        [
            {
                "repository": "github.com/acme/api",
                "state": "scanned",
                "gaps": [],
                "dependencies": [row],
                "nextCursor": "d1",
            },
            {"repository": "github.com/acme/api", "state": "scanned", "gaps": [], "dependencies": [DEPENDENCY]},
        ]
    )
    script = Script()
    script.route("POST", HOST, "/api/v1/dependencies", lambda _: response(next(pages)))
    async with scripted_client(script) as client:
        request = ListDependencies(repository="acme/api", limit=1)
        listed = [page async for page in client.pages.dependencies(request)]
    files = listed[0].dependencies[0].files
    assert [(f.path, [(u.location, u.contexts) for u in f.uses]) for f in files] == [
        ("src/Api/packages.lock.json", [("L12", ["net10.0"]), ("L40", [])]),
        ("uv.lock", [(None, [])]),
    ]
    assert [len(page.dependencies) for page in listed] == [1, 1]
    assert [json.loads(r.content).get("cursor") for r in script.requests] == [None, "d1"]


async def test_a_dependency_row_says_whether_advisories_are_checked_for_it_or_why_not() -> None:
    pinned: dict[str, Any] = {
        **DEPENDENCY,
        "ecosystem": "githubActions",
        "name": "actions/checkout",
        "canonicalName": "actions/checkout",
        "origin": "action",
        "version": "de0fac2e4500dabe0009e67214ff5f5447ce83dd",
        "directness": "direct",
        "security": {
            "check": "commitOrDigestPin",
            "openFindings": 0,
            "uncertainFindings": 0,
            "severity": None,
            "partialOverlaps": 0,
        },
        "files": [{"path": ".github/workflows/ci.yml", "kind": "manifest", "uses": [{"contexts": ["build"]}]}],
    }
    page = {
        "repository": "github.com/acme/api",
        "state": "scanned",
        "securityState": "scanned",
        "gaps": [],
        "dependencies": [pinned],
    }
    script = Script()
    script.route("POST", HOST, "/api/v1/dependencies", lambda _: response(page))
    async with scripted_client(script) as client:
        listed = await client.dependencies.list(ListDependencies(repository="acme/api"))
    security = listed.dependencies[0].security
    assert security is not None and security.check == "commitOrDigestPin"


async def test_a_declared_dependency_file_says_why_its_uses_have_no_installed_version() -> None:
    declared: dict[str, Any] = {
        **DEPENDENCY,
        "origin": "declared",
        "version": "^18.2.0",
        "directness": "direct",
        "files": [
            {
                "path": "packages/template/package.json",
                "kind": "manifest",
                "declaredReason": "notMatchedToLockfile",
                "uses": [{"contexts": []}],
            },
            {"path": "site/package.json", "kind": "manifest", "declaredReason": "someday", "uses": [{"contexts": []}]},
        ],
    }
    page = {"repository": "github.com/acme/api", "state": "scanned", "gaps": [], "dependencies": [declared]}
    use: dict[str, Any] = {
        "repository": "github.com/acme/api",
        "version": "v0.3.8",
        "origin": "declared",
        "directness": "direct",
        "files": [
            {"path": "go.mod", "kind": "manifest", "declaredReason": "noLockfileFormat", "uses": [{"contexts": []}]}
        ],
    }
    script = Script()
    script.route("POST", HOST, "/api/v1/dependencies", lambda _: response(page))
    script.route(
        "POST", HOST, "/api/v1/packages/uses", lambda _: response({"uses": [use], "total": 1, "revision": "r1"})
    )
    async with scripted_client(script) as client:
        listed = await client.dependencies.list(ListDependencies(repository="acme/api"))
        uses = await client.packages.list_uses(ListPackageUses(ecosystem="go", name="golang.org/x/text"))
    assert [f.declared_reason for f in listed.dependencies[0].files] == ["notMatchedToLockfile", "someday"]
    assert uses.uses[0].files[0].declared_reason == "noLockfileFormat"


async def test_a_declared_range_counts_the_advisories_that_affect_only_some_of_its_versions() -> None:
    declared: dict[str, Any] = {
        **DEPENDENCY,
        "origin": "declared",
        "version": "^4.3.4",
        "directness": "direct",
        "security": {
            "check": "checked",
            "openFindings": 1,
            "uncertainFindings": 0,
            "severity": "low",
            "partialOverlaps": 2,
        },
        "files": [{"path": "package.json", "kind": "manifest", "uses": [{"contexts": []}]}],
    }
    page = {"repository": "github.com/acme/api", "state": "scanned", "gaps": [], "dependencies": [declared]}
    use: dict[str, Any] = {
        "repository": "github.com/acme/api",
        "version": "^4.3.4",
        "origin": "declared",
        "directness": "direct",
        "files": [{"path": "package.json", "kind": "manifest", "uses": [{"contexts": []}], "partialOverlaps": 2}],
    }
    detail: dict[str, Any] = {
        "finding": {**FINDING, "origin": "declaredRange", "version": "^4.3.4", "state": "uncertain"},
        "matchKind": "declaredRange",
        "uncertainReason": "conditionalRange",
        "lastSeenAt": "2026-10-26T16:50:11Z",
        "coverageState": "scanned",
        "matches": [],
        "instances": [],
        "declarations": [],
        "relatedFindings": [],
    }
    script = Script()
    script.route("POST", HOST, "/api/v1/dependencies", lambda _: response(page))
    script.route(
        "POST", HOST, "/api/v1/packages/uses", lambda _: response({"uses": [use], "total": 1, "revision": "r1"})
    )
    script.route("POST", HOST, "/api/v1/security/finding", lambda _: response(detail))
    async with scripted_client(script) as client:
        listed = await client.dependencies.list(ListDependencies(repository="acme/api"))
        uses = await client.packages.list_uses(ListPackageUses(ecosystem="npm", name="debug"))
        read = await client.security.get_finding(GetSecurityFinding(repository="acme/api", finding_id="193"))
    security = listed.dependencies[0].security
    assert security is not None and security.partial_overlaps == 2
    assert uses.uses[0].files[0].partial_overlaps == 2
    assert (read.finding.origin, read.match_kind, read.uncertain_reason) == (
        "declaredRange",
        "declaredRange",
        "conditionalRange",
    )


async def test_a_package_use_holds_its_files_with_their_uses_contexts_and_findings() -> None:
    use: dict[str, Any] = {
        "repository": "github.com/acme/api",
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "version": "v4",
        "origin": "action",
        "directness": "direct",
        "files": [
            {
                "path": ".github/workflows/ci.yml",
                "kind": "manifest",
                "uses": [{"contexts": ["build"]}, {"contexts": ["test"]}],
            },
            {
                "path": ".github/workflows/release.yml",
                "kind": "manifest",
                "uses": [{"contexts": ["publish"]}],
                "findings": [{"findingId": "12", "state": "open", "advisoryId": "GHSA-6q48-6c7w-9gw2"}],
            },
        ],
    }
    script = Script()
    script.route(
        "POST", HOST, "/api/v1/packages/uses", lambda _: response({"uses": [use], "total": 1, "revision": "r1"})
    )
    async with scripted_client(script) as client:
        page = await client.packages.list_uses(ListPackageUses(ecosystem="githubActions", name="actions/checkout"))
    (row,) = page.uses
    assert (row.repository, row.version, row.origin, row.kind) == ("github.com/acme/api", "v4", "action", None)
    assert [(f.path, [u.contexts for u in f.uses], [x.finding_id for x in f.findings]) for f in row.files] == [
        (".github/workflows/ci.yml", [["build"], ["test"]], []),
        (".github/workflows/release.yml", [["publish"]], ["12"]),
    ]


async def test_package_use_pages_keep_the_first_revision() -> None:
    script = Script()
    pages = iter([uses("r1", "c1"), uses("r2", None)])
    script.route("POST", HOST, "/api/v1/packages/uses", lambda _: response(next(pages)))
    first: dict[str, Any] = {"findings": [FINDING], "nextCursor": "f1", "total": 1, "totalCapped": False}
    last: dict[str, Any] = {"findings": [], "total": 1, "totalCapped": False}
    findings = iter([first, last])
    script.route("POST", HOST, "/api/v1/security/findings", lambda _: response(next(findings)))
    async with scripted_client(script) as client:
        request = ListPackageUses(ecosystem="pypi", name="certifi", limit=1)
        assert [page.revision async for page in client.pages.package_uses(request)] == ["r1", "r2"]
        assert request.cursor is None and request.revision is None
        assert len([page async for page in client.pages.security_findings(ListSecurityFindings(states=["open"]))]) == 2
    sent = [json.loads(r.content) for r in script.requests]
    assert [(body.get("cursor"), body.get("revision")) for body in sent[:2]] == [(None, None), ("c1", "r1")]
    assert [body.get("cursor") for body in sent[2:]] == [None, "f1"]


async def test_invalid_requests_are_rejected_before_sending() -> None:
    script = Script()
    async with scripted_client(script) as client:
        calls = [
            lambda: client.dependencies.list(ListDependencies(repository=" ")),
            lambda: client.dependencies.list(ListDependencies(repository="acme/api", limit=101)),
            lambda: client.dependencies.list_text(ListDependencies(repository="acme/api", cursor="")),
            lambda: client.packages.complete(CompletePackages(prefix="a", limit=21)),
            lambda: client.packages.get_usage(GetPackageUsage(ecosystem="npm", name="")),
            lambda: client.packages.list_uses(ListPackageUses(ecosystem="npm", name="a", origin="installed")),
            lambda: client.security.list_findings(ListSecurityFindings(limit=0)),
            lambda: client.security.get_finding(GetSecurityFinding(repository="acme/api", finding_id="0")),
            lambda: client.security.get_finding_text(GetSecurityFinding(repository="acme/api", finding_id="x1")),
            lambda: client.security.list_advisories(ListAdvisories(limit=0)),
            lambda: client.security.get_advisory(" "),
        ]
        for call in calls:
            with pytest.raises(CorfedoError) as error:
                await call()
            assert error.value.failure is CorfedoFailure.INVALID_REQUEST
    assert script.requests == []


async def test_a_coverage_label_this_version_does_not_know_is_kept() -> None:
    script = Script()
    script.route("POST", HOST, "/api/v1/dependencies", lambda _: text("dependencies\n", "someday"))
    async with scripted_client(script) as client:
        listed = await client.dependencies.list_text(ListDependencies(repository="acme/api"))
    assert listed == DependencyText("dependencies\n", "someday")
