# Zapier and webhooks

## Zapier
Use the Acme Scheduler app in Zapier with triggers such as **New booking**, **Booking cancelled** and **New client**. Zapier checks for new bookings every 1–15 minutes depending on your Zapier plan.

If a trigger stops firing, open the Zap and click **Test trigger**. If the test fails, reconnect the Acme Scheduler account in Zapier; connections break when the API key used by Zapier is revoked or the connecting user is removed from the team.

## Webhooks
Admins add webhook endpoints under **Settings → Developers → Webhooks**. Available events include `appointment.created`, `appointment.updated`, `appointment.cancelled` and `client.created`. Failed deliveries are retried for 24 hours.

## Client contact details in payloads
Client email addresses and phone numbers are included in webhook and Zapier payloads only when **Share client contact details with integrations** is turned on under **Settings → Privacy**. If phone numbers are missing from payloads, check this setting first.
