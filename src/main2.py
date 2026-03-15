# main2.py - Human (white) vs AI (black) using Board2 for everything
import pygame
import sys

from constants import *
from board2 import Board as Board2  # fast board with move logic added
from square import Square
from move import Move

from game import Game  # only for GUI

from board2 import decode_bitboards

import os
import sys
from piece import *

# ── Add cppengine to Python module search path ────────────────────────────────
cppengine_path = r"C:\Users\Moham\Downloads\Chess AI\src\cppengine"
sys.path.insert(0, cppengine_path)
os.environ['PATH'] = cppengine_path + os.pathsep + os.environ['PATH']

import cpp_engine  # now should load properlyy
from ai import find_best_move_cpp_nn

cpp_engine.init_book(r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\M11.2.bin")
# cpp_engine.init_book(r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\Cerebellum_Light_Poly.bin")
# cpp_engine.init_book(r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\Titans.bin")
cpp_engine.init_tb(r"C:\Users\Moham\Downloads\syzygy345")
print(f"TB largest: {cpp_engine.tb_largest()} pieces")


class MainPvAI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Chess: Human vs AI")

        # fast board (Board2) handles moves, valid_move, en passant, game over
        self.board = Board2()
        self.next_player = 'white'
        self.game_over = None

        # GUI helper for drawing board, pieces, hover, last move, etc.
        self.gui = Game()   # only use for draw functions
        self.gui.board = self.board
        self.dragger = self.gui.dragger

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

            pygame.display.update()
            clock.tick(60)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

                # -------------------
                # HUMAN MOVE (white)
                # -------------------
                if event.type == pygame.MOUSEBUTTONDOWN and self.next_player == 'white':
                    self.dragger.update_mouse(event.pos)
                    r, c = self.dragger.mouseY // square_size, self.dragger.mouseX // square_size
                    square = self.board.squares[r][c]
                    if square.has_piece() and square.piece.color == 'white':
                        # calculate legal moves using fast AI method
                        square.piece.moves = self.board.ai_calc_moves(r, c, legal_only=True)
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
                        self.board.set_en_passant_true(self.dragger.piece)
                        self.board.side_to_move = 'black'
                        self.dragger.undrag_piece()
                        self.gui.play_sound(captured)

                        if self.board.is_game_over():
                            self.game_over = self.board.is_game_over()
                            print(f"Game Over: {self.game_over}")
                        else:
                            self.next_player = 'black'
                            pygame.event.post(pygame.event.Event(pygame.USEREVENT))
                    self.dragger.undrag_piece()

                # -------------------
                # AI MOVE (black)
                # -------------------
                elif event.type == pygame.USEREVENT and self.next_player == 'black' and not self.game_over:
                    print("AI is thinking...")
                    # print(f"=== AI TURN {self.board.side_to_move} next={self.next_player} ===")

                    
                    #DEBUG
                    # bbs, side, castling, ep_file = self.board.to_bitboards()
                    # print(f"DEBUG: side={side} castling={castling:04b} ep_file={ep_file}")
                    # # Print all 12 bitboards as hex
                    # NAMES = ['WP','WN','WB','WR','WQ','WK','BP','BN','BB','BR','BQ','BK']
                    # for i, bb in enumerate(bbs):
                    #     if bb != 0:
                    #         print(f"  {NAMES[i]}: {hex(bb)}")
                    # import time
                    # t0 = time.time()
                    # #debug
                    # print(f"Castling rights: {self.board.castling_rights}")
                    # import ctypes
                    # # quick key check - just print what position we're at
                    # print(f"White pieces on board: ", end="")
                    # for r in range(8):
                    #     for c in range(8):
                    #         p = self.board.squares[r][c].piece
                    #         if p and p.color == 'white':
                    #             print(f"{p.name}({chr(ord('a')+c)}{8-r})", end=" ")
                    # print()

                    #nn c++
                    ai_move = find_best_move_cpp_nn(self.board,depth=5)
                    # elapsed = time.time() - t0

                    # source = "BOOK" if elapsed < 0.05 else "SEARCH"
                    # print(f"Move source: {source} ({elapsed*1000:.0f}ms)")

                    if ai_move:
                        init_r, init_c, fin_r, fin_c = ai_move
                        from_sq = chr(ord('a') + fin_c) + str(8 - init_r)  
                        to_sq   = chr(ord('a') + fin_c) + str(8 - fin_r)
                        print(f"AI move: ({init_r},{init_c}) -> ({fin_r},{fin_c})")

                        # Reconstruct GUI squares & piece using coordinates only
                        gui_initial_sq = self.board.squares[init_r][init_c]
                        gui_final_sq   = self.board.squares[fin_r][fin_c]
                        gui_piece = gui_initial_sq.piece

                        # Safety check
                        if gui_piece is None:
                            print("Warning: GUI piece at expected source square missing — skipping AI move.")
                        else:
                            # Apply move using GUI board objects
                            move_obj = Move(gui_initial_sq, gui_final_sq)
                            captured, prev_moved, prev_last, moved_pieces = self.board.apply_move(gui_piece, move_obj)
                            # Debug — print d-file after move
                            print(f"After AI move ({init_r},{init_c})->({fin_r},{fin_c}):")
                            for r in range(8):
                                p = self.board.squares[r][3].piece  # col 3 = d-file
                                if p:
                                    print(f"  d-file row {r}: {p.name} {p.color} moved={p.moved}")
                            # # DEBUG - print board state after AI move
                            # print(f"After AI move: castling_rights={self.board.castling_rights}")
                            # # Check rook positions after castling
                            # if isinstance(gui_piece, King):
                            #     print(f"King moved to ({fin_r},{fin_c})")
                            #     for r in range(8):
                            #         for c in range(8):
                            #             p = self.board.squares[r][c].piece
                            #             if p and p.__class__.__name__ == 'rook':
                            #                 print(f"  Rook at ({r},{c})")
                           

                            # Update en-passant (if needed)
                            self.board.set_en_passant_true(gui_piece)

                            # Optional cleanup
                            try:
                                gui_piece.clear_moves()
                            except Exception:
                                pass

                            # 🔹 Switch turn
                            self.next_player = 'white'
                            self.board.side_to_move = 'white'  # Keep Python board in sync

                            # Check for game over
                            result = self.board.is_game_over()
                            if result:
                                self.game_over = True
                                if result == "black_wins":
                                    print("Game Over! Black wins!")
                                elif result == "white_wins":
                                    print("Game Over! White wins!")
                                elif result == "stalemate":
                                    print("Game Over! Stalemate!")
                                elif result == "draw_repetition":
                                    print("Game Over! Draw by threefold repetition!")

                    




if __name__ == "__main__":
    main = MainPvAI()
    main.run()




