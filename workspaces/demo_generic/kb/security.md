# Security incidents: compromised accounts and leaked API keys

## If you think your account was compromised
Act immediately:
1. Reset your password from the login page. If you can't log in because the password was changed, use **Forgot password**; if the email address was also changed, contact support right away.
2. Go to **Profile → Security → Sign out all sessions**.
3. Turn on two-factor authentication.
4. Ask an admin to review the **Audit log** (Business plan) for changes made by your account.

Report suspected account takeovers to security@acmescheduler.example. Our security team responds to account takeover reports within 4 hours, every day.

## If an API key was exposed
1. Go to **Settings → Developers → API keys** and click **Revoke** on the exposed key. Revocation takes effect immediately; requests with that key are rejected.
2. Create a new key and update your integrations.
3. Check **Settings → Developers → API keys → Usage** to see requests made with the old key over the last 90 days, including IP addresses.
4. If you see requests you don't recognise, email security@acmescheduler.example.
