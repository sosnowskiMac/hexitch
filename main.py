"""
main.py – Entry point for the Hex game.

Two human players take turns clicking hexagons.
The game ends when one player connects their edges.
"""

import sys

import pygame

from board     import Board
from interface import Interface
from constants import PLAYER_BLUE, PLAYER_RED
from mcts      import MCTS
from agents      import RandomAgent, BridgeAgent, MCTSAgent
from mcts_config import ACTIVE_CONFIG


BOARD_SIZE   = 11
WINDOW_TITLE = "Hex"
FPS          = 60

MODE_PVP = "pvp"
MODE_PVM = "pvm"
MODE_MVM = "mvm"

AGENT_BLUE = MCTSAgent(ACTIVE_CONFIG)
AGENT_RED  = BridgeAgent()
# AGENT_RED  = MCTSAgent(ACTIVE_CONFIG)

AGENTS = [AGENT_BLUE, AGENT_RED]


def main() -> None:
    pygame.init()
    pygame.display.set_caption(WINDOW_TITLE)
    clock = pygame.time.Clock()
    
    mode = MODE_PVM
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()

    if mode not in (MODE_PVP, MODE_PVM, MODE_MVM):
        print("Usage: python main.py [pvp|pvm|mvm]")
        sys.exit(1)

    board     = Board(BOARD_SIZE)
    interface = Interface(BOARD_SIZE)

    current_player = PLAYER_BLUE
    running = True
    
    last_opponent_move = None

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif (
                event.type == pygame.MOUSEBUTTONUP
                and not is_ai_turn(mode, current_player)
            ):
                cell = interface.highlight_hovered()

                if cell is not None and board.make_move(current_player, cell):
                    interface.place_stone(cell, current_player)
                    last_opponent_move = cell
                    
                    if board.check_win(current_player):
                        name = "Blue" if current_player == PLAYER_BLUE else "Red"
                        print(f"{name} wins!")
                        running = False

                    current_player ^= 1

        if running and is_ai_turn(mode, current_player):
            best_move = AGENTS[current_player].select_move(
                board,
                current_player,
                last_opponent_move,
            )

            if best_move is not None:
                board.make_move(current_player, best_move)
                interface.place_stone(best_move, current_player)
                last_opponent_move = best_move

                if board.check_win(current_player):
                    name = "Blue" if current_player == PLAYER_BLUE else "Red"
                    print(f"{name} wins!")
                    running = False

                current_player ^= 1

        interface.screen.fill((0, 0, 0))
        interface.draw_board()

        if not is_ai_turn(mode, current_player):
            interface.highlight_hovered()

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()
    
def is_ai_turn(mode, player):
    if mode == MODE_MVM:
        return True

    if mode == MODE_PVM:
        return player == PLAYER_RED

    return False

if __name__ == "__main__":
    main()