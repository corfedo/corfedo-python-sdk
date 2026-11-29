"""The Corfedo API client."""

from __future__ import annotations

from pathlib import Path
from types import TracebackType

import httpx2

from ._auth.api_key import CorfedoApiKey
from ._auth.api_key_credential import ApiKeyCredential
from ._auth.credentials import CorfedoCredentials
from ._auth.session_credential import CorfedoSessionRenewal, SessionCredential
from ._http.transport import ApiTransport, Credential, create_http_client
from ._options import CorfedoClientOptions
from ._pages import CorfedoPages
from .ai import AiOperations
from .operations import (
    CodeOperations,
    CompletionsOperations,
    ConnectionOperations,
    ContextOperations,
    DependencyOperations,
    PackageOperations,
    RepositoryOperations,
    ScopeOperations,
    SearchOperations,
    SecurityOperations,
    SymbolsOperations,
)


class CorfedoClient:
    """Client for the public API with a fixed, verified connection: code reads and Corfedo's agent.

    Constructors perform no I/O. The first operation verifies the connection and pins it
    for the client's lifetime. The client owns its HTTP connections; close it with
    ``aclose()`` or ``async with``.
    """

    connection: ConnectionOperations
    repositories: RepositoryOperations
    scope: ScopeOperations
    contexts: ContextOperations
    dependencies: DependencyOperations
    packages: PackageOperations
    security: SecurityOperations
    search: SearchOperations
    code: CodeOperations
    symbols: SymbolsOperations
    completions: CompletionsOperations
    ai: AiOperations
    pages: CorfedoPages

    def __init__(
        self,
        credentials: CorfedoApiKey | CorfedoCredentials,
        options: CorfedoClientOptions | None = None,
        *,
        renew: CorfedoSessionRenewal | None = None,
    ) -> None:
        """Creates a client for an API key or a human session without connecting.

        A human session without ``renew`` ends at its access token's expiry; with it, the client replaces the
        credentials shortly before expiry. API keys renew themselves.
        """
        self._setup(credentials, options or CorfedoClientOptions(), None, renew=renew)

    @classmethod
    def from_api_key_file(cls, path: str | Path, options: CorfedoClientOptions | None = None) -> CorfedoClient:
        """Reads and validates an API-key file, then creates a client."""
        return cls(CorfedoApiKey.from_file(path), options)

    @classmethod
    def _create(
        cls,
        credentials: CorfedoApiKey | CorfedoCredentials,
        options: CorfedoClientOptions | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        credential: Credential | None = None,
        renew: CorfedoSessionRenewal | None = None,
    ) -> CorfedoClient:
        client = object.__new__(cls)
        client._setup(credentials, options or CorfedoClientOptions(), transport, credential, renew)
        return client

    def _setup(
        self,
        credentials: CorfedoApiKey | CorfedoCredentials,
        options: CorfedoClientOptions,
        transport: httpx2.AsyncBaseTransport | None,
        credential: Credential | None = None,
        renew: CorfedoSessionRenewal | None = None,
    ) -> None:
        options.validate()
        http = create_http_client(transport)
        self._http = http
        if isinstance(credentials, CorfedoApiKey):
            if renew is not None:
                raise TypeError("API keys renew themselves; renew applies to human sessions.")
            base = credentials.api_base_uri
            owned = ApiKeyCredential(credentials, options, http, transport)
            self._owned: ApiKeyCredential | None = owned
            credential = credential or owned
        elif isinstance(credentials, CorfedoCredentials):  # pyright: ignore[reportUnnecessaryIsInstance]
            base = credentials.binding.api_base_uri
            self._owned = None
            credential = credential or SessionCredential(credentials, options, http, renew)
        else:
            raise TypeError("An API key or complete session credentials are required.")
        api = ApiTransport(base, credential, options, http)
        self._api = api
        self.connection = ConnectionOperations(api)
        self.repositories = RepositoryOperations(api)
        self.scope = ScopeOperations(api)
        self.contexts = ContextOperations(api)
        self.dependencies = DependencyOperations(api)
        self.packages = PackageOperations(api)
        self.security = SecurityOperations(api)
        self.search = SearchOperations(api)
        self.code = CodeOperations(api)
        self.symbols = SymbolsOperations(api)
        self.completions = CompletionsOperations(api)
        self.ai = AiOperations(api)
        self.pages = CorfedoPages(self)

    async def aclose(self) -> None:
        """Closes HTTP connections and releases the credential; later operations raise ``RuntimeError``."""
        self._api.close()
        if self._owned is not None:
            await self._owned.aclose()
        await self._http.aclose()

    async def __aenter__(self) -> CorfedoClient:
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self.aclose()
