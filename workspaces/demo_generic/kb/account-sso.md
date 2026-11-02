# Google single sign-on (SSO)

Google SSO is available on the Business plan. Admins enable it under **Settings → Security → Single sign-on**.

## Setting up
1. Enter your company's Google Workspace domain (for example, yourclinic.com).
2. Choose whether team members can still log in with a password. We recommend keeping password login enabled for one admin as a fallback.
3. Save. Team members see **Sign in with Google** on the login page.

## Redirect loop after enabling SSO
A redirect loop on the login page usually means the email address in Acme Scheduler doesn't match the Google account's domain, or the browser has an old session cookie.
1. Check that the domain entered in SSO settings exactly matches the users' Google Workspace domain.
2. Ask users to clear cookies for acmescheduler.example or try a private window.
3. If the loop affects everyone, an admin with password login can temporarily disable SSO and re-enable it after correcting the domain.
