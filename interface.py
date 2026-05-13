import pygame
import pygame.gfxdraw
import numpy as np

RED = (222, 29, 47)
BLUE = (0, 121, 251)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)
BLACK = (40, 40, 40)
GRAY = (70, 70, 70)
BLANK = (0, 0 , 0, 0)

class Interface:
    def __init__(self, size: int):
        self.size = size
        self.hexagon_radius = 20
        self.x_offset, self.y_offset = 50, 50
        self.screen = pygame.display.set_mode((self.x_offset + self.hexagon_radius * 2 * size + self.hexagon_radius * size,
                                               self.y_offset + self.hexagon_radius * 1.75 * size))
        
        self.rects = []
        self.colors = [WHITE] * (size ** 2)
    
    # are both coordinates and index needed?
    def draw_hexagon(self, surface: pygame.Surface, coordinates: tuple, hex_index: int, outline_color: tuple = (40, 40, 40, 0)):
        points = []
        points_outline = []
        outline_offset = 3
        outline_overlay = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        for i in range(6):
            # TODO Pre calculate the coords
            angle = np.radians(i * 60 + 30)
            x = coordinates[0] + self.hexagon_radius * np.cos(angle)
            y = coordinates[1] + self.hexagon_radius * np.sin(angle)
            points.append((x, y))
            x = coordinates[0] + (self.hexagon_radius + outline_offset) * np.cos(angle)
            y = coordinates[1] + (self.hexagon_radius + outline_offset) * np.sin(angle)
            points_outline.append((x, y))
        pygame.gfxdraw.filled_polygon(surface, points, self.colors[hex_index])
        pygame.gfxdraw.aapolygon(surface, points, BLACK)
        pygame.gfxdraw.aapolygon(surface, points_outline, outline_color)
        
        x, y = coordinates
        
        self.rects.append(pygame.draw.rect(outline_overlay,
                                           BLANK,
                                           pygame.Rect(
                                                x - self.hexagon_radius,
                                                y - self.hexagon_radius,    
                                                self.hexagon_radius * 2,
                                                self.hexagon_radius * 2
                                            ),
                                           1
                                           )
                          )
        
        surface.blit(outline_overlay, (0, 0))
        
    def draw_board(self):
        hex_index = 0
        for row in range(self.size):
            for col in range(self.size):
                self.draw_hexagon(self.screen, self.get_coordinates(row, col), hex_index)
                hex_index += 1

    def get_coordinates(self, row: int, col: int) -> tuple:
        x = self.x_offset + (2 * self.hexagon_radius * col) + self.hexagon_radius * row
        y = self.y_offset + (1.75 * self.hexagon_radius * row)
        
        return (x, y)
    
    def get_hovered_hexagon(self):
        mouse_pos = pygame.mouse.get_pos()
        for idx, rect in enumerate(self.rects):
            if rect.collidepoint(mouse_pos):
                row = idx // self.size
                col = idx % self.size
                self.draw_hexagon(self.screen, self.get_coordinates(row, col), idx, GREEN)
                return idx
        return None
    
    def handle_click(self, pos):
        for idx, rect in enumerate(self.rects):
            if rect.collidepoint(pos):
                return idx
        return None