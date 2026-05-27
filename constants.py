"""Shared constants for the Hex game."""

# ── Players ──────────────────────────────────────────────────────────────────
PLAYER_BLUE  = 0   # connects LEFT ↔ RIGHT
PLAYER_RED   = 1   # connects TOP  ↔ BOTTOM
EMPTY        = 0   # cell is unoccupied  (same value as PLAYER_BLUE intentionally;
                   # emptiness is checked via board_state == EMPTY before reading player)

# ── Colours (RGB) ─────────────────────────────────────────────────────────────
RED    = (222,  29,  47)
BLUE   = (  0, 121, 251)
GREEN  = (  0, 255,   0)
WHITE  = (255, 255, 255)
BLACK  = ( 40,  40,  40)
GRAY   = ( 70,  70,  70)
BLANK  = (  0,   0,   0,   0)   # transparent

# Indexed by player; index 2 = empty cell colour
PLAYER_COLORS = [BLUE, RED, WHITE]
