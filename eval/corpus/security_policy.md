# Information Security Policy

All Helios Robotics employees and contractors must follow these baseline security controls to protect customer warehouse data and fleet infrastructure.

## Authentication and Credentials

- Every employee must store work credentials in **1Password Business**. Sharing passwords over chat or email is prohibited.
- Multi-factor authentication (MFA) is mandatory on all corporate accounts. Access to production FleetCore clusters and robot fleet management consoles requires **hardware FIDO2 security keys** (SMS and app-based TOTP are not sufficient for production).

## Endpoint Security

- Full-disk encryption is mandatory on all company laptops: **FileVault** on macOS and **LUKS** on Linux.
- Laptops must automatically lock after 5 minutes of inactivity.

## Logging and Retention

- Standard application and network logs are retained for **90 days** in encrypted storage.
- Security audit logs (authentication events, permission changes, and production access records) are retained for **365 days** to support compliance reviews.

## Vulnerability Disclosure

Suspected security vulnerabilities or exposed credentials must be reported immediately to `security@helios-robotics.example`. External researchers may use the same address for responsible disclosure.
