"""Shared conventions for the tool domains: helpers that must return a tool
*error string* (never raise) so the model sees a structured result. Kept here
so the "inputs out of supported range" guard and its magnitude limit have one
home instead of a copy per physics/chemistry-style domain."""

# Beyond this magnitude a formula's arithmetic stops being physically
# meaningful (and risks float overflow); reject rather than return nonsense.
MAX_MAGNITUDE = 1e15


def reject_out_of_range(*values: float, limit: float = MAX_MAGNITUDE) -> str | None:
    """Return a tool error string if any value exceeds ±`limit`, else None."""
    if any(abs(v) > limit for v in values):
        return "Error: inputs out of supported range."
    return None
