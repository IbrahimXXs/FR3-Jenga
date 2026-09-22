"""Failure precedence shared by action cleanup and persistent episodes."""

# Cleanup may discover a more severe failure, but cannot turn one into a
# routine timeout/success. All observed failures remain in the event journal.
FAILURE_PRIORITY = {
    "withdrawal_timeout": 10,
    "transit_failed": 15,
    "disturbance_abort": 20,
    "collision_abort": 30,
    "collapse": 40,
    "numerical_failure": 50,
}


def primary_failure(events):
    return max(events, key=lambda event: FAILURE_PRIORITY.get(event["reason"], 0)) if events else None
