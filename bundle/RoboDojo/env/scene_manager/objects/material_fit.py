"""Friction values from the layout's authored physics block."""

DEFAULT_FRICTION = 0.8


def friction_pair(physics_config):
    """Return ``(static, dynamic)`` with dynamic never above static.

    Layouts mostly author a single ``friction`` value. Reading only the
    static/dynamic keys silently ignored 46k of those values and left the old
    default dynamic (1.5) above static (0.6), which is backwards. A zero is a
    placeholder, not a frictionless object.
    """
    config = physics_config or {}
    authored = config.get("friction")
    base = float(authored) if authored not in (None, 0, 0.0) else DEFAULT_FRICTION
    static = float(config.get("static_friction", base))
    dynamic = float(config.get("dynamic_friction", base))
    if dynamic > static:
        dynamic = static
    return max(static, 0.0), max(dynamic, 0.0)
