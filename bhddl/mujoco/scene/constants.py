"""Where a body goes when it is out of play. A leaf module: the mechanisms read these
without importing the scene assembly."""

HIDDEN_POS = (0.0, 0.0, -100.0)
#: A body whose z is below this is parked, not placed (metres); derived from HIDDEN_POS.
HIDDEN_Z_CUTOFF = HIDDEN_POS[2] / 2.0
