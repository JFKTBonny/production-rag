# Security Policy

All Nimbus employees and contractors must follow this policy. Exceptions require written approval from the Security team.

## Access control

Production access is granted through just-in-time requests in the access portal. Requests expire after 4 hours and must reference a ticket or incident. Standing production access is not permitted for anyone, including administrators.

Multi-factor authentication with a hardware security key is mandatory for all accounts. SMS codes are not an accepted second factor.

## Passwords and secrets

Passwords must be at least 14 characters long and stored in the company password manager. Secrets such as API keys and database credentials must never be committed to source control; store them in the secrets vault. A leaked secret must be rotated within 1 hour of discovery and reported to `security@nimbus.example`.

## Laptops

Company laptops must have full-disk encryption enabled and must lock automatically after 5 minutes of inactivity. Operating system security updates must be installed within 7 days of release.

## Data classification

Data is classified as **Public**, **Internal**, **Confidential**, or **Restricted**. Customer data is always Restricted. Restricted data may not be copied to personal devices, pasted into external tools, or shared outside the company without a signed data processing agreement.

## Reporting incidents

Report suspected security incidents, including lost devices and phishing emails you clicked, to the Security team immediately via the `#security-help` channel or by phone. Do not attempt to investigate on your own. Reporting quickly is never punished.
