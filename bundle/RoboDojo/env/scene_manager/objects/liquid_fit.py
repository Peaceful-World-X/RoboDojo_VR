"""Fit a tabletop liquid into its bottle.

The authored liquid mesh is wider than the glass cavity. The old particle
skin was 2.5 cm, thicker than that cavity, so the liquid was pushed out
through the bottle and sat on the table.
"""

# Shrink the spawn cloud in local XY (radius) and Z (fill height).
LIQUID_CLOUD_SCALE = (0.78, 0.78, 0.68)
# contact > rest > solid rest, and the sum of the particle radius and the
# solid rest must stay inside a ~31 mm bottle cavity.
LIQUID_CONTACT_M = 0.008
LIQUID_REST_M = 0.0045
LIQUID_PARTICLE_CONTACT_M = 0.006
LIQUID_PARTICLE_REST_M = 0.0035
LIQUID_SOLID_REST_M = 0.004
CONTAINER_SDF_RESOLUTION = 256
BOTTLE_INNER_RADIUS_M = 0.031


def liquid_fits_in_bottle(inner_radius=BOTTLE_INNER_RADIUS_M):
    """True when a particle can rest inside the scaled bottle cavity."""
    occupied = LIQUID_PARTICLE_REST_M + LIQUID_SOLID_REST_M
    cavity = inner_radius * min(LIQUID_CLOUD_SCALE[0], LIQUID_CLOUD_SCALE[1])
    skins_ordered = (
        LIQUID_CONTACT_M > LIQUID_REST_M > LIQUID_SOLID_REST_M > 0
        and LIQUID_PARTICLE_CONTACT_M > LIQUID_PARTICLE_REST_M > 0
    )
    return skins_ordered and occupied < cavity and max(LIQUID_CLOUD_SCALE) < 1


def container_sdf_resolution(path):
    """Thin glass needs a finer distance field than a bowl or a toaster."""
    text = str(path).lower()
    if "wuliangye" in text:
        return CONTAINER_SDF_RESOLUTION
    return None
