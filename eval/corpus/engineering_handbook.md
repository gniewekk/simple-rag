# Engineering Handbook

This handbook documents standard software development, testing, and release practices at Helios Robotics.

## Languages and Services

- FleetCore backend services and internal data tooling are written in **Python 3.12**.
- On-robot embedded firmware and real-time motor controllers are written in **Rust**.
- The operator web dashboard is built with TypeScript and React.

## Code Review and Continuous Integration

Every change to the `main` branch must go through a pull request with at least **2 approving reviews** from engineers on the owning team. Direct pushes to `main` are disabled.

Automated CI runs unit tests, static type checks, and linting on every pull request. The maximum allowed CI test suite timeout is **12 minutes**; suites exceeding this limit fail the build and must be optimized before merging.

## Releases and Incident Response

- Production FleetCore releases follow a **bi-weekly cadence on Tuesdays at 10:00 UTC**.
- Firmware updates for customer robots are staged first on the internal Gdansk test track for 48 hours before gradual rollout.
- For **Severity P1** production incidents (complete fleet halt or safety-related alert), the on-call engineer must acknowledge and begin triage within **15 minutes**.
- Post-incident reviews are written within 3 business days and focus on root causes rather than individual blame.
