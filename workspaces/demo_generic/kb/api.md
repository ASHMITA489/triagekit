# API basics: keys, OAuth apps, pagination and rate limits

The REST API is available on the Team plan and above. Base URL: `https://api.acmescheduler.example/v2`.

## API keys
Admins create API keys under **Settings → Developers → API keys**. A key has the same access as an admin, so store it securely and never commit it to source control.

## OAuth apps
To build a tool that acts on behalf of users, register an OAuth app under **Settings → Developers → OAuth apps**. Enter a name and redirect URL to receive a client ID and secret. OAuth apps use the authorization-code flow and can request scopes such as `appointments:read` and `clients:write`.

## Pagination
List endpoints such as `GET /v2/appointments` return 50 results per page by default; set `limit` up to 200. Each response includes `next_page_token`; pass it as `page_token` to get the next page. When `next_page_token` is null, you have reached the last page.

## Rate limits
Each API key or OAuth token can make 5 requests per second, with bursts up to 20. Requests over the limit get HTTP 429 with a `Retry-After` header saying how many seconds to wait. Use backoff and pagination with a larger `limit` to stay under the limit. Enterprise plans can request higher limits.
