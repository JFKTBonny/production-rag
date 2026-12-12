# Incident Response Runbook

This runbook describes how the Nimbus Cloud platform team responds to production incidents.

## Severity levels

- **SEV1**: complete outage of a core service (API, dashboard, or storage) or confirmed data loss. Page the on-call engineer and the incident commander immediately. Status page update within 15 minutes.
- **SEV2**: major degradation, such as error rates above 5% or p95 latency above 2 seconds for more than 10 minutes. Page the on-call engineer. Status page update within 30 minutes.
- **SEV3**: minor degradation with a workaround. Create a ticket; no page outside business hours.

## On-call rotation

The primary on-call rotation changes every Monday at 10:00 CET. The secondary on-call is the previous week's primary. If the primary does not acknowledge a page within 5 minutes, PagerDuty escalates to the secondary, and after a further 10 minutes to the engineering manager.

## First 15 minutes

1. Acknowledge the page and join the `#inc-active` Slack channel.
2. Declare the severity. When unsure between two levels, choose the higher one; it can be downgraded later.
3. Assign an incident commander (IC). For SEV1 the IC must not be the person debugging.
4. Post the first status update, even if it only says the issue is under investigation.

## Common error codes

### E-4012: storage quorum lost

Raised when fewer than 2 of the 3 storage replicas in a region respond. Do **not** restart the storage nodes. First check the network partition dashboard, then fail over reads to the secondary region with `nimbusctl storage failover --region <region> --reads-only`.

### E-5003: API gateway saturation

The API gateway is rejecting requests because connection pools are exhausted. Scale the gateway with `nimbusctl gateway scale --replicas +4` and check for a client retry storm in the request logs.

## After the incident

A blameless postmortem is required for every SEV1 and SEV2 within 5 business days. The postmortem must include a timeline, the root cause, the customer impact, and action items with owners and due dates.
