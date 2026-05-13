from interface import Interface, BLUE
from logic import check_win, make_move
from union_find import UnionFind
import pygame

def main():
    print("Hello from hex-mcts!")
    size = 11
    player = 0
    interface = Interface(size)
    union_find = [UnionFind(size * size + 4) for _ in range(2)]
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONUP:
                if make_move(union_find[player], interface.colors, player, interface.get_hovered_hexagon()):
                    if check_win(union_find[player], player):
                        print(f"Player {player} wins!")
                        running = False
                    player = 1 - player
        
        interface.screen.fill((0, 0, 0))
        interface.draw_board()
        interface.get_hovered_hexagon()
        pygame.display.flip()
        
    pygame.quit()


if __name__ == "__main__":
    main()
