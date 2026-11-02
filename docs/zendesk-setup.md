# Connecting TriageKit to Zendesk

New tickets in Zendesk are sent to TriageKit by a webhook. TriageKit triages them and writes the
result back as an **internal note** (never a public reply), plus optional `triagekit_*` tags.

```
Zendesk trigger (ticket created) --signed webhook--> POST /api/webhooks/zendesk
        ^                                                    | mask PII, classify, draft,
        |                                                    | escalation rules
        +---- internal note + tags (Tickets API) <-----------+
```

Everything below fits in the 14-day Support trial. Steps 1–3 take about 15 minutes.

## 1. API token (for the write-back)

1. Admin Center → **Apps and integrations → APIs → Zendesk API**.
2. Enable **Token access**, click **Add API token**, name it `triagekit`, copy it.
3. Set on the server (Render dashboard → service → **Environment**, or `.env` locally):

   | Variable | Value |
   |---|---|
   | `ZENDESK_SUBDOMAIN` | `yourname` for `yourname.zendesk.com` |
   | `ZENDESK_EMAIL` | the admin email the token belongs to |
   | `ZENDESK_API_TOKEN` | the token |
   | `ZENDESK_WORKSPACE` | optional, default `vendor_zendesk` |
   | `ZENDESK_ADD_TAGS` | optional, `0` to skip tags |

## 2. Webhook

1. Admin Center → **Apps and integrations → Webhooks → Create webhook**.
2. Choose **Trigger or automation**.
3. Endpoint URL: `https://triagekit.onrender.com/api/webhooks/zendesk`. Use **POST**, request
   format **JSON**, authentication **None**. The request is authenticated by its signature instead.
4. Create it, then open the webhook and **reveal the signing secret**. Set it as
   `ZENDESK_WEBHOOK_SECRET` on the server and redeploy or restart.

Requests with a missing or wrong signature get `401`. If `ZENDESK_WEBHOOK_SECRET` is not set,
the endpoint returns `503`.

## 3. Trigger

1. Admin Center → **Objects and rules → Business rules → Triggers → Add trigger**.
2. Name: `TriageKit: triage new tickets`.
3. Conditions, **Meet ALL**: `Ticket` · `Is` · `Created`.
4. Actions: **Notify by → Active webhook** → the webhook from step 2, with this JSON body:

   ```json
   {
     "ticket_id": "{{ticket.id}}",
     "subject": "{{ticket.title}}",
     "body": "{{ticket.verbatim_description}}"
   }
   ```

   `{{ticket.verbatim_description}}` is the first comment as plain text. Don't use
   `{{ticket.description}}`, which adds the requester's name and date. If the JSON arrives
   broken (for example from an unescaped placeholder), or `body` is empty, TriageKit keeps the
   `ticket_id` and fetches the ticket through the API.

The trigger fires only on creation. TriageKit's own note is an update, so it can't loop.
Retried deliveries are deduplicated on `zendesk-<ticket id>`.

## 4. Try it

Create a ticket, for example by emailing your Zendesk support address or using **Add → Ticket**.
Use one from `workspaces/vendor_zendesk/tickets.csv`. Within a few seconds (about a minute if
the free Render instance was asleep) the ticket gets:

- an internal note with the category, priority, sentiment and confidence; the escalation reasons
  if any; the suggested reply; and the help-center articles it cites;
- tags such as `triagekit_billing_plans`, `triagekit_priority_high` and `triagekit_escalate`,
  which you can use for views and routing.

The same ticket appears in the TriageKit inbox (workspace `vendor_zendesk`) with the full trace.

**Note on cold starts:** Zendesk webhooks time out after about 12 seconds. If the free Render
instance is asleep, the first delivery may time out while the server wakes up. Zendesk retries
it, and duplicates are ignored. Open the TriageKit URL before recording a demo to wake it up.

## Local testing without Zendesk

Sign a request yourself:

```powershell
$env:ZENDESK_WEBHOOK_SECRET='dev-secret'
python -m uvicorn app.main:app --port 8000
```

```python
import base64, hashlib, hmac, httpx, json
body = json.dumps({"ticket_id": "1001", "subject": "Trigger not firing",
                   "body": "Our VIP trigger doesn't assign new tickets to Tier 2."}).encode()
ts = "2026-11-02T10:00:00Z"
sig = base64.b64encode(hmac.new(b"dev-secret", ts.encode() + body, hashlib.sha256).digest())
print(httpx.post("http://localhost:8000/api/webhooks/zendesk", content=body, headers={
    "X-Zendesk-Webhook-Signature": sig.decode(),
    "X-Zendesk-Webhook-Signature-Timestamp": ts,
    "Content-Type": "application/json"}).json())
```

Without `ZENDESK_SUBDOMAIN`, `ZENDESK_EMAIL` and `ZENDESK_API_TOKEN`, the ticket is triaged but
nothing is written back.
