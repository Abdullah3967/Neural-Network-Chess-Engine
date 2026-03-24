# main2.py - Human (white) vs AI (black) using Board2 for everything
import pygame
import sys

from constants import *
from board2 import Board as Board2 
from square import Square
from move import Move

from game import Game  # only for GUI

import os
from piece import *

# ── Add cppengine to Python module search path ────────────────────────────────
cppengine_path = r"C:\Users\Moham\Downloads\Chess AI\src\cppengine"
sys.path.insert(0, cppengine_path)
os.environ['PATH'] = cppengine_path + os.pathsep + os.environ['PATH']

import cpp_engine  # now should load properlyy
from ai import *

cpp_engine.init_book(r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\M11.2.bin") #opening book
# cpp_engine.init_book(r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\Cerebellum_Light_Poly.bin")
# cpp_engine.init_book(r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\Titans.bin")
cpp_engine.init_tb(r"C:\Users\Moham\Downloads\syzygy345") #tablebase
print(f"TB largest: {cpp_engine.tb_largest()} pieces")


class MainPvAI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Chess: Human vs AI")
        self.banner_font = pygame.font.SysFont("arial", 34, bold=True)
        self.banner_subfont = pygame.font.SysFont("arial", 22)

        # fast board (Board2) handles moves, valid_move, en passant, game over
        self.board = Board2()
        self.next_player = 'white'
        self.game_over = None
        self.game_over_message = None

        # GUI helper for drawing board, pieces, hover, last move, etc.
        self.gui = Game()   # only use for draw functions
        self.gui.board = self.board
        self.dragger = self.gui.dragger

    def set_game_over_status(self, result):
        self.game_over = result

        if result == "black_wins":
            self.game_over_message = "Game Over - Engine won by checkmate"
        elif result == "white_wins":
            self.game_over_message = "Game Over - You won by checkmate"
        elif result == "stalemate":
            self.game_over_message = "Game Over - Stalemate"
        elif result == "draw_repetition":
            self.game_over_message = "Game Over - Draw by repetition"
        else:
            self.game_over_message = "Game Over"

    def draw_game_over_banner(self):
        if not self.game_over_message:
            return

        overlay = pygame.Surface((WIDTH, 110), pygame.SRCALPHA)
        overlay.fill((20, 20, 20, 210))
        rect = overlay.get_rect(center=(WIDTH // 2, HEIGHT // 2))
        self.screen.blit(overlay, rect)

        title = self.banner_font.render("Game Over", True, (245, 245, 245))
        title_rect = title.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 18))
        self.screen.blit(title, title_rect)

        subtitle = self.banner_subfont.render(self.game_over_message.replace("Game Over - ", ""), True, (230, 230, 230))
        subtitle_rect = subtitle.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 20))
        self.screen.blit(subtitle, subtitle_rect)

    def run(self):
        clock = pygame.time.Clock()
        while True:
            # Draw GUI exactly like main.py
            self.gui.show_background(self.screen)
            self.gui.show_last_move(self.screen)
            self.gui.show_moves(self.screen)
            self.gui.show_pieces(self.screen)
            self.gui.show_hover(self.screen)

            if self.dragger.dragging:
                self.dragger.update_blit(self.screen)

            self.draw_game_over_banner()

            pygame.display.update()
            clock.tick(60)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
    
    
                # -------------------
                # HUMAN MOVE (white)
                # -------------------
                if event.type == pygame.MOUSEBUTTONDOWN and self.next_player == 'white': #only allow dragging when whites turn
                    self.dragger.update_mouse(event.pos)
                    r, c = self.dragger.mouseY // square_size, self.dragger.mouseX // square_size
                    square = self.board.squares[r][c]
                    if square.has_piece() and square.piece.color == 'white': #only white pieces can be moved
                        # calculate legal moves using fast AI method
                        square.piece.moves = self.board.ai_calc_moves(r, c, legal_only=True) # before dragging calculate piece legal moves and show them
                        self.dragger.save_initial(event.pos)
                        self.dragger.drag_piece(square.piece)

                elif event.type == pygame.MOUSEMOTION:
                    r, c = event.pos[1] // square_size, event.pos[0] // square_size
                    self.gui.set_hover(r, c)
                    if self.dragger.dragging:
                        self.dragger.update_mouse(event.pos)
                        self.gui.show_background(self.screen)
                        self.gui.show_last_move(self.screen)
                        self.gui.show_moves(self.screen)
                        self.gui.show_pieces(self.screen)
                        self.gui.show_hover(self.screen)
                        self.dragger.update_blit(self.screen)

                elif event.type == pygame.MOUSEBUTTONUP and self.dragger.dragging:
                    self.dragger.update_mouse(event.pos)
                    r, c = self.dragger.mouseY // square_size, self.dragger.mouseX // square_size
                    move = Move(Square(self.dragger.initial_row, self.dragger.initial_col), Square(r, c))
                    if self.board.valid_move(self.dragger.piece, move):
                        captured = self.board.squares[r][c].has_piece()
                        self.board.move(self.dragger.piece, move)
                        update_cpp_hash_history(self.board) # c++ engine repitition
                        self.board.set_en_passant_true(self.dragger.piece)
                        self.board.side_to_move = 'black'
                        self.dragger.undrag_piece()
                        self.gui.play_sound(captured)

                        result = self.board.is_game_over() #check game over after move
                        if result:
                            self.set_game_over_status(result)
                            print(f"Game Over: {result}")
                        else:
                            self.next_player = 'black'
                            pygame.event.post(pygame.event.Event(pygame.USEREVENT))
                    self.dragger.undrag_piece()

                # -------------------
                # AI MOVE (black)
                # -------------------
                elif event.type == pygame.USEREVENT and self.next_player == 'black' and not self.game_over:
                    print("AI is thinking...")

                    # ai.py converts the Python board into bitboards, runs the C++ search,
                    # and returns a GUI-friendly move tuple.
                    ai_move = find_best_move_cpp_nn_experimental(self.board, depth=8)

                    if ai_move:
                        promotion = None
                        # The engine may return either a normal 4-field move or
                        # a 5-field move when promotion information is included.
                        if len(ai_move) >= 5:
                            init_r, init_c, fin_r, fin_c, promotion = ai_move
                        else:
                            init_r, init_c, fin_r, fin_c = ai_move

                        # Convert matrix coordinates into human-readable chess squares
                        # just for logging and safety diagnostics.
                        file_letters = 'abcdefgh'
                        from_sq_name = file_letters[init_c] + str(8 - init_r)
                        to_sq_name   = file_letters[fin_c]  + str(8 - fin_r)

                        # Look up the live GUI-board squares and piece objects that
                        # correspond to the move returned by the C++ engine.
                        gui_initial_sq = self.board.squares[init_r][init_c]
                        gui_final_sq   = self.board.squares[fin_r][fin_c]
                        gui_piece      = gui_initial_sq.piece
                        target_piece   = gui_final_sq.piece

                        # Safety check: if the returned source square is empty,
                        # something is out of sync, so skip the move.
                        if gui_piece is None:
                            print(f"WARNING: No piece at {from_sq_name} — skipping AI move.")
                        else:
                            # Safety check: this branch is only for black AI moves.
                            if gui_piece.color != 'black':
                                print(f"ILLEGAL AI MOVE BLOCKED: black to move but source has {gui_piece.color} {gui_piece.__class__.__name__} on {from_sq_name}")
                                print(f"Requested move: {from_sq_name} -> {to_sq_name}")
                                print(f"Board FEN: {self.board.to_fen()}")
                                self.game_over = True
                                continue

                            piece_name = gui_piece.__class__.__name__
                            if target_piece:
                                target_name = target_piece.__class__.__name__

                            # Rebuild the engine move as a Python Move so Board2 can apply it.
                            move_obj = Move(gui_initial_sq, gui_final_sq, promotion=promotion)
                            captured, prev_moved, prev_last, moved_pieces = self.board.apply_move(gui_piece, move_obj)
                            # Keep the C++ repetition/hash history aligned with the live board.
                            update_cpp_hash_history(self.board)
                            self.board.set_en_passant_true(gui_piece)

                        # Switch turn
                        self.next_player = 'white'
                        self.board.side_to_move = 'white'

                        result = self.board.is_game_over()
                        if result:
                            self.set_game_over_status(result)
                            if result == "black_wins":
                                print("Game Over! Black wins!")
                            elif result == "white_wins":
                                print("Game Over! White wins!")
                            elif result == "stalemate":
                                print("Game Over! Stalemate!")
                            elif result == "draw_repetition":
                                print("Game Over! Draw by threefold repetition!")

                    else:
                        print("Black has no moves. Game over.")
                        self.game_over = True
                    




if __name__ == "__main__":
    main = MainPvAI()
    main.run()




