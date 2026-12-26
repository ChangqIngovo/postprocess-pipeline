"""Incline an x–y disc about its fixed line of nodes, the x axis."""

import numpy as np


def direction(inclination):
    """Return the y and z components of the receding unit vector."""
    if not 0 <= inclination <= 90:
        raise ValueError("--inclination must be finite and between 0 and 90 degrees")
    if inclination == 90:
        return 1.0, 0.0  # keep the original edge-on orientation exactly
    angle = np.deg2rad(inclination)  # angle measured from the disc normal
    return float(np.sin(angle)), float(np.cos(angle))  # rotation in the y–z plane


def project(data, inclination, gas, stars, velocity=True):
    """Return a shallow copy with sky height in *_z and receding velocity in vy."""
    s, c = direction(inclination)
    sky = data.copy()
    if inclination == 90:
        return sky
    for key, needed in (("gas", gas), ("star", stars)):
        if needed:
            y = np.asarray(data[key + "_y"], dtype=float)
            height = -c * y  # the sky vertical points toward −y when face-on
            if inclination > 0:
                height += s * np.asarray(data[key + "_z"], dtype=float)  # project onto (0,−c,s)
            sky[key + "_z"] = height
    if gas and velocity:
        vlos = c * np.asarray(data["vz"], dtype=float)  # vertical gas motion
        if inclination > 0:
            vlos += s * np.asarray(data["vy"], dtype=float)  # Sofue arXiv:1608.08350, Eq. 30 for circular orbits
        sky["vy"] = vlos
    return sky
