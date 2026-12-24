"""Settings for tests that are not about the limits: none of them gets in the way."""

NO_LIMITS: dict[str, int] = {
    "demo_tickets_per_visitor_hour": 10_000,
    "demo_tickets_per_ip_hour": 10_000,
    "demo_tickets_per_ip_day": 10_000,
    "demo_tickets_per_day": 10_000,
    "demo_runs_per_visitor": 10_000,
    "demo_runs_per_ip": 10_000,
    "demo_runs_total": 10_000,
    "demo_starts_per_ip_hour": 10_000,
    "demo_starts_per_ip_day": 10_000,
    "demo_active_visitors": 10_000,
    "demo_streams_per_visitor": 10_000,
}
