"""Expected RGB content and complete encoded dimensions for a SeedVR2 scale."""

import math


def scale_geometry(width, height, scale):
    if not 1 <= scale <= 4:
        raise ValueError("scale must be in [1.0, 4.0]")
    content = tuple(2 * math.floor(n * scale / 2 + 0.5) for n in (width, height))
    return content, tuple((n + 15) // 16 * 16 for n in content)
