# API keys

An API-key file holds the trusted HTTPS workspace URL, the client and connection binding,
and a private P-256 key. Operators create it with the platform's `api-key create` or
`api-key set-keys` command; only public keys reach the platform. Protect the file as a credential
and keep it out of source control.

The file is a strict JSON object:

```json
{
  "type": "corfedo_api_key",
  "apiBaseUri": "https://corfedo.example.com/",
  "clientId": "ck_example",
  "clientConnectionId": "33333333-3333-3333-3333-333333333333",
  "tenantId": "22222222-2222-2222-2222-222222222222",
  "actorId": "11111111-1111-1111-1111-111111111111",
  "key": {
    "kty": "EC", "crv": "P-256", "kid": "<RFC 7638 thumbprint>",
    "x": "<base64url>", "y": "<base64url>", "d": "<base64url>"
  }
}
```

`CorfedoApiKey.from_file` and `CorfedoApiKey.from_json` reject:

- unknown, missing and duplicate members (at any level);
- files that are empty, larger than 64 KiB or not strict UTF-8;
- an `apiBaseUri` that is not an absolute HTTPS deployment prefix ending in `/` (no user info,
  query, fragment, `\`, `%` or dot segments);
- a `clientId` that is empty, longer than 100 characters or contains whitespace or control
  characters, and empty or malformed GUIDs;
- coordinates that are not canonical unpadded base64url of exactly 32 bytes, a `kid` that is not
  the RFC 7638 thumbprint of `{crv, kty, x, y}`, and a private scalar that does not produce the
  stated public point.

Every rejection is the same `ValueError` without detail. `CorfedoApiKey` redacts itself in
`repr` and `str`.

```python
from corfedo import CorfedoClient

async with CorfedoClient.from_api_key_file(os.environ["CORFEDO_API_KEY_FILE"]) as client:
    await client.connection.get()  # optional fail-fast verification
```

`from_api_key_file` reads the file synchronously and construction performs no network I/O. The first operation discovers the issuer and resource
([authentication](authentication.md)), signs an ES256 client assertion (`typ`
`client-authentication+jwt`, audience the issuer, fresh `jti`, 60-second lifetime) and requests
a token with the `resource` parameter and no `scope` parameter. It then verifies
`api/v1/connection`: an API-key connection, DPoP-bound, with the key file's client, connection,
tenant and actor and the discovered resource; any difference is `ConnectionMismatch`. Concurrent
operations share one attempt; a failed or cancelled attempt caches nothing. Renewal starts when
fewer than 30 seconds remain, keeps the pinned issuer and resource and verifies the connection
again. A changed binding on renewal quarantines the client: later operations fail with
`ReauthorizationRequired`.

Each client holds an in-memory P-256 proof key distinct from the assertion key. Token requests
carry DPoP proofs and require `token_type` DPoP; API requests send `Authorization: DPoP` with a
fresh proof binding the method, the URL without query and the token hash. A copied access token
cannot be used without the proof key.

One `CorfedoApiKey` can be shared by several clients. Losing the file requires rotation: the
platform cannot return private keys. `api-key set-keys` keeps registered keys by ID and adds
public keys, with one or two keys in the final set. Retiring a key blocks new assertions; access
tokens already issued keep their expiry. Revoking the connection invalidates it and every token
issued under it.
