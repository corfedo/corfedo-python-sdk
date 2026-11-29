# Authentication

The SDK supports two ways to authenticate. Both start from the trusted HTTPS workspace URL
(for example `https://corfedo.example.com/`) and produce a client pinned to one connection (tenant, actor, client and resource).

| Mode | For | Entry point |
| --- | --- | --- |
| API key | Services and headless agents | `CorfedoClient.from_api_key_file(path)` ([API keys](api-keys.md)) |
| Human sign-in | Notebooks and local tools run by a person | `CorfedoAuthentication.sign_in(options)`, then `CorfedoClient(credentials)` |

## Discovery

Both modes send one unauthenticated `GET api/v1/authentication`, relative to the workspace URL.
`CorfedoAuthentication.discover(api_base_uri)` returns the same result:

```json
{
  "issuer": "https://corfedo.example.com/",
  "resource": "https://corfedo.example.com/api",
  "dpop": { "algs": ["ES256"] }
}
```

The issuer is the workspace's current URL and the resource is its API. Discovery sends no credentials, follows no redirects, accepts no compressed
bodies and reads at most 16 KiB within the request deadline. Additive fields are ignored; missing
or malformed metadata is `ProtocolIncompatible`, and there is no fallback issuer. The issuer's
OAuth metadata (`<issuer>/.well-known/openid-configuration`) must name the same issuer.

A workspace whose address changed names its new URL as the issuer while the previous URL keeps
serving the API. Discovery then emits a `UserWarning` asking to update the configured URL; signing
in and API calls continue to work.

OAuth traffic goes only to the issuer's HTTPS origin, follows no redirects, keeps no cookies,
accepts no compressed bodies, reads at most 256 KiB per response and is never retried.

## Human sign-in

```python
from corfedo import CorfedoAuthentication, CorfedoClient, HumanAuthenticationOptions

credentials = await CorfedoAuthentication.sign_in(
    HumanAuthenticationOptions(api_base_uri="https://corfedo.example.com/")
)
async with CorfedoClient(credentials) as client:
    ...
```

`sign_in` uses the authorization code flow with PKCE (S256). It starts a one-shot listener for
`http://localhost/corfedo/callback` on every loopback address of `localhost` with one dynamic
port (a `localhost` that resolves to a non-loopback address is `ProtocolIncompatible`), opens the
authorization URL with `webbrowser.open` and exchanges the code with a DPoP proof. The whole
sign-in must finish within five minutes; cancelling the task cancels it.

`HumanAuthenticationOptions`:

| Option | Default | Notes |
| --- | --- | --- |
| `api_base_uri` | required | The workspace URL |
| `client_id` | `https://clients.corfedo.ai/sdk.json` | Another public client, normally the application's own Client ID Metadata Document URL |
| `tenant_id`, `actor_id` | none | When set, the signed-in connection must match them |
| `redirect_uri` | `http://localhost/corfedo/callback` | Registered loopback callback without a port |
| `scopes` | code read, dependency read and `offline_access` | `offline_access` with one or more of the code, dependency, security (`corfedo:repositories:security:read`), AI (`corfedo:ai:invoke`) and saved-context (`corfedo:tenant:contexts:read`, `corfedo:tenant:contexts:write`, `corfedo:tenant:workspace-contexts:write`) scopes |
| `proof_key` | in-memory P-256 key | A `ProofKey` the tokens are bound to |
| `open_browser` | `webbrowser.open` | A `BrowserOpener`, `(url) -> None` or awaitable, for example to print the URL in a notebook |

Sign-in checks the options before any request: an option of the wrong type (for example `scopes`
as a list rather than a tuple of strings) raises `TypeError` naming the option, and an unsupported
value raises `ValueError`.

The response must carry a refresh token. The SDK then verifies `api/v1/connection`, which
supplies the tenant and actor chosen in the browser, and returns `CorfedoCredentials`
(`binding`, `access_token`, `expires_at`, `refresh_token`, `proof_key`), redacted in `repr`.

The default client ID is the Corfedo SDK's
[Client ID Metadata Document](https://datatracker.ietf.org/doc/draft-ietf-oauth-client-id-metadata-document/):
a public client with the `http://localhost/corfedo/callback` redirect (any port),
authorization-code and refresh grants and DPoP-bound tokens. The workspace issuer fetches the
document when sign-in starts, so it needs outbound HTTPS to `clients.corfedo.ai`. An application's
own document must allow the same redirect, grants and DPoP binding.

## Keeping a session

The SDK persists nothing. An application that keeps a session stores the credentials (the access
and refresh tokens are secrets) together with their proof key. The default proof key lives in
process memory, so such a session ends with the process; supply a `ProofKey` (`public_jwk` and an
ES256 `sign`) backed by durable key storage to keep sessions across processes.

A client built from credentials verifies them on its first operation. Without a renewal callback
it never refreshes them; once they expire, operations fail with `AuthenticationRequired`. To continue:

```python
credentials = await CorfedoAuthentication.refresh(credentials)  # one refresh grant, no API call
# Store the replacement before using it: refresh tokens rotate.
credentials = await CorfedoAuthentication.verify(credentials)  # checks the binding, bounds expiry
client = CorfedoClient(credentials)
```

For long-lived clients, pass `renew`: the client calls it shortly before the access token expires,
at most once at a time, and continues with the credentials it returns. A refresh rotates the refresh
token, so the callback runs under the application's own lock, returns a replacement another process
already stored if there is one, and otherwise refreshes and stores the replacement first. If it raises,
the client fails that and every later operation with `ReauthorizationRequired`, with the exception as
`__cause__`; it never repeats a renewal.

```python
async def renew(current: CorfedoCredentials) -> CorfedoCredentials:
    async with store.lock():  # the application's session store
        stored = await store.load()
        if stored.access_token != current.access_token:
            return stored
        replacement = await CorfedoAuthentication.refresh(current)
        await store.save(replacement)
        return replacement


client = CorfedoClient(credentials, renew=renew)
```

`refresh` performs exactly one refresh grant and returns replacement credentials; do not replay a
refresh whose outcome is unknown. `verify` checks the connection against the credentials' binding
and bounds their expiry by the connection's. A changed binding is `ConnectionMismatch`; an
`invalid_grant` refresh is `ReauthorizationRequired` and requires a new sign-in.
