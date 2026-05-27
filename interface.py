"""
interface.py – Pygame rendering for the Hex board.
"""
 
from __future__ import annotations
 
import math
 
import pygame
import pygame.gfxdraw
 
from constants import BLACK, WHITE, GREEN, BLANK, PLAYER_COLORS
 
 
_HEX_ANGLES_RAD: list[float] = [math.radians(i * 60 + 30) for i in range(6)]


class Interface:
    """Manages the Pygame window and all draw operations."""
 
    def __init__(self, size: int, hex_radius: int = 20, offset: int = 50) -> None:
        self.size        = size
        self.hex_radius  = hex_radius
        self.offset      = offset
 
        window_w = offset + hex_radius * 2 * size + hex_radius * size
        window_h = offset + int(hex_radius * 1.75 * size)
        self.screen = pygame.display.set_mode((window_w, window_h))
 
        self._cell_colors: list[tuple[int, int, int]] = [WHITE] * (size * size)
 
        # Bounding rectangles rebuilt each frame; used for hover detection
        self._bounding_rects: list[pygame.Rect] = []
        
    def draw_board(self) -> None:
        """Draw every cell"""
        self._bounding_rects.clear()
        for index in range(self.size * self.size):
            row, col = divmod(index, self.size)
            self._draw_hex(self._cell_center(row, col), index)
 
    def highlight_hovered(self) -> int | None:
        """
        Highlight the cell under the mouse cursor.
 
        Returns the hovered cell index, or None if no cell is hovered.
        Must be called *after* draw_board so the rects are populated.
        """
        mouse = pygame.mouse.get_pos()
        for index, rect in enumerate(self._bounding_rects):
            if rect.collidepoint(mouse):
                row, col = divmod(index, self.size)
                self._draw_hex(self._cell_center(row, col), index, outline=GREEN)
                return index
        return None
 
    def place_stone(self, index: int, player: int) -> None:
        """Record a player's move so future frames show the correct colour."""
        self._cell_colors[index] = PLAYER_COLORS[player]
        
    def _cell_center(self, row: int, col: int) -> tuple[float, float]:
        """Return the pixel centre of cell (row, col)."""
        x = self.offset + 2 * self.hex_radius * col + self.hex_radius * row
        y = self.offset + 1.75 * self.hex_radius * row
        return x, y
 
    def _hex_vertices(
        self, cx: float, cy: float, radius: float
    ) -> list[tuple[float, float]]:
        return [
            (cx + radius * math.cos(a), cy + radius * math.sin(a))
            for a in _HEX_ANGLES_RAD
        ]
 
    def _draw_hex(
        self,
        center: tuple[float, float],
        index:  int,
        outline: tuple[int, int, int] = BLACK,
    ) -> None:
        cx, cy         = center
        fill_color     = self._cell_colors[index]
        inner_pts      = self._hex_vertices(cx, cy, self.hex_radius)
        outer_pts      = self._hex_vertices(cx, cy, self.hex_radius + 3)
 
        # Filled cell + anti-aliased inner border
        pygame.gfxdraw.filled_polygon(self.screen, inner_pts, fill_color)
        pygame.gfxdraw.aapolygon(self.screen, inner_pts, BLACK)
 
        # Optional outer outline
        if outline != BLACK:
            overlay = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
            pygame.gfxdraw.aapolygon(overlay, outer_pts, outline)
            self.screen.blit(overlay, (0, 0))
 
        # Store bounding rect for hit-testing
        self._bounding_rects.append(
            pygame.Rect(
                cx - self.hex_radius,
                cy - self.hex_radius,
                self.hex_radius * 2,
                self.hex_radius * 2,
            )
        )
