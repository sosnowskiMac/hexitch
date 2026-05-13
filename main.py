from interface import Interface

import pygame

def main():
    print("Hello from hex-mcts!")
    interface = Interface(size=11)
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONUP:
                interface.colors[interface.get_hovered_hexagon()] = interface.blue
        
        interface.screen.fill((0, 0, 0))
        interface.draw_board()
        interface.get_hovered_hexagon()
        pygame.display.flip()
        
    pygame.quit()


if __name__ == "__main__":
    main()
