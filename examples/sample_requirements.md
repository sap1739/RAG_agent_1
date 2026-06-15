# Sample Requirement Document

## Authentication

REQ-AUTH-001: The application must allow registered users to log in using email and password.

REQ-AUTH-002: The application shall lock the account for 15 minutes after five failed login attempts.

REQ-AUTH-003: Password reset must send a one-time link to the registered email address and the link must expire after 30 minutes.

REQ-AUTH-004: Unauthorized users must not access account settings or personal information.

## Audit

REQ-AUD-001: The system should record login success, login failure, password reset request, and account lockout events in the audit log.

