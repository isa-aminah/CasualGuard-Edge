import math

def braking_displacement(v0: float, deceleration: float, elapsed: float) -> float:
    """Distance travelled under constant deceleration, capped at stopping distance.

    Units must be consistent:
    v0: distance/second
    deceleration: distance/second²
    elapsed: seconds
    """
    if not all(
            math.isfinite(value)
            for value in (v0, deceleration, elapsed)
        ):
            raise ValueError("Braking parameters must be finite.")
    
    if v0 < 0:
        raise ValueError("Initial speed must be non-negative.")
    if deceleration < 0:
        raise ValueError("Deceleration must be non-negative.")
    if elapsed < 0:
        raise ValueError("Elapsed time must be non-negative.")

    if v0 == 0:
        return 0.0

    if deceleration == 0:
        return v0 * elapsed

    stopping_time = v0 / deceleration
    t = min(elapsed, stopping_time)

    return v0 * t - 0.5 * deceleration * t**2

