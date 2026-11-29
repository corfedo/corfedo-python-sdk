r"""Searches with an API key, prints paths, snippets and coverage for up to two pages, then reads the
start of the first file found.

Usage: CORFEDO_API_KEY_FILE=key.json python examples/basic_search.py "where are search requests parsed"
       CORFEDO_API_KEY_FILE=key.json python examples/basic_search.py '"PlatformComposition" OR /Require\w+/'
"""

import asyncio
import os
import sys

from corfedo import CorfedoClient, CorfedoError, CorfedoFailure
from corfedo.models import CodeFileSearchResult, CodeLineSelection, ReadCodeFile, SearchCode, SearchCodeOptions


async def main(query: str) -> None:
    async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
        first: CodeFileSearchResult | None = None
        try:
            request = SearchCode(query=query, options=SearchCodeOptions(page_size=10))
            async for page in client.pages.search(request, maximum_pages=2):
                for result in page.results:
                    if not isinstance(result, CodeFileSearchResult):
                        continue
                    first = first or result
                    print(f"{result.repository}/{result.path}")
                    if result.content_match and result.content_match.chunks:
                        print("  " + result.content_match.chunks[0].content.split("\n")[0])
                print(f"status: {page.status}")
                for coverage in page.repositories:
                    if coverage.state != "complete":
                        print(f"incomplete: {coverage.repository_id} ({coverage.state})")
        except CorfedoError as error:
            # The traversal stops at maximum_pages while more pages remain.
            if error.failure is not CorfedoFailure.PAGINATION_LIMIT_REACHED:
                raise
            print("more results are available")

        if first is not None:
            file = await client.code.read_file(
                ReadCodeFile(repository=first.repository, path=first.path, lines=CodeLineSelection(start=1, end=20))
            )
            if file.status == "found":
                print(f"\n{file.repository}/{file.path} at {file.revision}:")
                print(file.content.decode("utf-8", "replace"))


if __name__ == "__main__":
    try:
        asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "where are search requests parsed"))
    except CorfedoError as error:
        # Messages are fixed text; the failure, server code and correlation ID identify the cause.
        sys.exit(f"{error} ({error.server_code or error.failure}, correlation {error.correlation_id})")
