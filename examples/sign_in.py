"""Signs in through the system browser, searches as the signed-in user, then refreshes the session.

For notebooks and local tools. The SDK persists nothing: the application keeps ``credentials``
(its tokens are secrets) together with their proof key. The default proof key lives in process
memory, so a session ends with the process unless the application supplies its own ``ProofKey``.

Usage: python examples/sign_in.py https://corfedo.example.com/ "where are search requests parsed"
"""

import asyncio
import sys

from corfedo import CorfedoAuthentication, CorfedoClient, HumanAuthenticationOptions
from corfedo.models import SearchCode


async def main(api_base_uri: str, query: str) -> None:
    credentials = await CorfedoAuthentication.sign_in(HumanAuthenticationOptions(api_base_uri=api_base_uri))
    binding = credentials.binding
    print(f"Signed in to tenant {binding.tenant_id} as {binding.actor_id}; expires {credentials.expires_at}.")

    async with CorfedoClient(credentials) as client:
        page = await client.search.search(SearchCode(query=query))
        print(f"{len(page.results)} results, status {page.status}")

    # A client never refreshes a human session. Before the access token expires, refresh, keep the
    # replacement (refresh tokens rotate), verify it and open a new client with it.
    credentials = await CorfedoAuthentication.refresh(credentials)
    credentials = await CorfedoAuthentication.verify(credentials)
    print(f"Refreshed; expires {credentials.expires_at}.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python examples/sign_in.py <API base URL> [query]")
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "where are search requests parsed"))
