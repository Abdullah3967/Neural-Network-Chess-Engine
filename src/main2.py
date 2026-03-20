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
from ai import *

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
    #     self.setup_ep_test()

    #     pygame.time.set_timer(pygame.USEREVENT, 500)
    
    # def setup_ep_test(self):
    #     from piece import Pawn, Rook, King, Bishop, Knight
        
    #     # Clear board
    #     for r in range(8):
    #         for c in range(8):
    #             self.board.squares[r][c].piece = None
        
    #     # Kings
    #     self.board.squares[0][6].piece = King('black')
    #     self.board.squares[0][6].piece.moved = True
    #     self.board.squares[7][6].piece = King('white')
    #     self.board.squares[7][6].piece.moved = True
        
    #     # White pawns on c5 and e5 — ready to EP capture
    #     self.board.squares[3][4].piece = Pawn('white')
    #     self.board.squares[3][4].piece.moved = True
    #     self.board.squares[3][2].piece = Pawn('white')
    #     self.board.squares[3][2].piece.moved = True
        
    #     # Black pawn on d7 — will double push to d5
    #     self.board.squares[1][3].piece = Pawn('black')
    #     self.board.squares[1][3].piece.moved = False
        
    #     # Extra pieces — balanced, no mating threats
    #     self.board.squares[7][0].piece = Rook('white')
    #     self.board.squares[7][0].piece.moved = False
    #     self.board.squares[7][1].piece = Bishop('white')
    #     self.board.squares[7][1].piece.moved = False
        
    #     self.board.squares[0][0].piece = Bishop('black')
    #     self.board.squares[0][0].piece.moved = False
    #     self.board.squares[2][5].piece = Knight('black')
    #     self.board.squares[2][5].piece.moved = True

    #     self.board.squares[6][5].piece = Pawn('white')
    #     self.board.squares[6][5].piece.moved = False
    #     self.board.squares[1][1].piece = Pawn('black')
    #     self.board.squares[1][1].piece.moved = False

    #     # Disable castling
    #     self.board.castling_rights = {
    #         'white': {'K': False, 'Q': False},
    #         'black': {'K': False, 'Q': False}
    #     }
        
    #     self.board.white_king_pos = (7, 6)
    #     self.board.black_king_pos = (0, 6)
    #     self.board.side_to_move = 'black'
    #     self.next_player = 'black'
    #     self.board.en_passant_file = None
        
    #     print("EP test: black d7 pawn will double push, white c5/e5 pawns can EP capture")
    #     print(f"Total pieces: 10")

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
                        update_cpp_hash_history(self.board)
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

                    # # Print bitboards BEFORE search
                    # bbs_before, side_before, _, _ = self.board.to_bitboards()
                    # print(f"BITBOARDS BEFORE SEARCH (side={side_before}):")
                    # BB_NAMES = ['WP','WN','WB','WR','WQ','WK','BP','BN','BB','BR','BQ','BK']
                    # for i, bb in enumerate(bbs_before):
                    #     if bb != 0:
                    #         print(f"  {BB_NAMES[i]}: {bin(bb)}")

                    ai_move = find_best_move_cpp_nn_experimental(self.board, depth=8)

                    if ai_move:
                        promotion = None
                        if len(ai_move) >= 5:
                            init_r, init_c, fin_r, fin_c, promotion = ai_move
                        else:
                            init_r, init_c, fin_r, fin_c = ai_move

                        file_letters = 'abcdefgh'
                        from_sq_name = file_letters[init_c] + str(8 - init_r)
                        to_sq_name   = file_letters[fin_c]  + str(8 - fin_r)

                        gui_initial_sq = self.board.squares[init_r][init_c]
                        gui_final_sq   = self.board.squares[fin_r][fin_c]
                        gui_piece      = gui_initial_sq.piece
                        target_piece   = gui_final_sq.piece

                        if gui_piece is None:
                            print(f"WARNING: No piece at {from_sq_name} — skipping AI move.")
                        else:
                            if gui_piece.color != 'black':
                                print(f"ILLEGAL AI MOVE BLOCKED: black to move but source has {gui_piece.color} {gui_piece.__class__.__name__} on {from_sq_name}")
                                print(f"Requested move: {from_sq_name} -> {to_sq_name}")
                                print(f"Board FEN: {self.board.to_fen()}")
                                self.game_over = True
                                continue

                            piece_name = gui_piece.__class__.__name__
                            if target_piece:
                                target_name = target_piece.__class__.__name__
                            #     print(f"AI move: {piece_name} ({gui_piece.color}) {from_sq_name} captures {target_name} ({target_piece.color}) on {to_sq_name}")
                            # else:
                            #     print(f"AI move: {piece_name} ({gui_piece.color}) {from_sq_name} -> {to_sq_name}")

                            # print(f"BOARD BEFORE:")
                            # for r in range(8):
                            #     for c in range(8):
                            #         p = self.board.squares[r][c].piece
                            #         if p:
                            #             sq_name = file_letters[c] + str(8 - r)
                            #             print(f"  {p.__class__.__name__} ({p.color}) on {sq_name}")

                            move_obj = Move(gui_initial_sq, gui_final_sq, promotion=promotion)
                            gui_piece.moves = self.board.ai_calc_moves(init_r, init_c, legal_only=True)
                            if not self.board.valid_move(gui_piece, move_obj):
                                print(f"ILLEGAL AI MOVE BLOCKED: {piece_name} ({gui_piece.color}) {from_sq_name} -> {to_sq_name}")
                                print(f"Board FEN: {self.board.to_fen()}")
                                print("Python legal moves from source:")
                                for m in gui_piece.moves:
                                    src = file_letters[m.initial.col] + str(8 - m.initial.row)
                                    dst = file_letters[m.final.col] + str(8 - m.final.row)
                                    print(f"  {src} -> {dst}")
                                self.game_over = True
                                continue
                            captured, prev_moved, prev_last, moved_pieces = self.board.apply_move(gui_piece, move_obj)
                            update_cpp_hash_history(self.board) 
                            # total = sum(1 for r in range(8) for c in range(8) if self.board.squares[r][c].piece)
                            # bbs, _, _, _ = self.board.to_bitboards()
                            # bb_total = sum(bin(bb).count('1') for bb in bbs)
                            # if total != bb_total:
                            #     #print(f"BOARD MISMATCH: squares={total} bitboards={bb_total}")
                            #     # Print all squares with pieces
                            #     for r in range(8):
                            #         for c in range(8):
                            #             p = self.board.squares[r][c].piece
                            #             if p:
                            #                 bit = 1 << ((7-r)*8+c)
                            #                 found_in_bb = any(bbs[i] & bit for i in range(12))
                            #                 if not found_in_bb:
                            #                     print(f"  GHOST IN SQUARES: {p.name} {p.color} on {r},{c}")

                            # print(f"BOARD AFTER:")
                            # for r in range(8):
                            #     for c in range(8):
                            #         p = self.board.squares[r][c].piece
                            #         if p:
                            #             sq_name = file_letters[c] + str(8 - r)
                            #             print(f"  {p.__class__.__name__} ({p.color}) on {sq_name}")

                            # # Print bitboards AFTER move
                            # bbs_after, side_after, _, _ = self.board.to_bitboards()
                            # print(f"BITBOARDS AFTER MOVE (side={side_after}):")
                            # for i, bb in enumerate(bbs_after):
                            #     if bb != 0:
                            #         print(f"  {BB_NAMES[i]}: {bin(bb)}")

                            # # Ghost pawn check — compare before and after
                            # wp_before = bin(bbs_before[0]).count('1')
                            # bp_before = bin(bbs_before[6]).count('1')
                            # wp_after  = bin(bbs_after[0]).count('1')
                            # bp_after  = bin(bbs_after[6]).count('1')
                            
                            # if wp_after > wp_before:
                            #     print(f"GHOST WHITE PAWN CREATED: {wp_before} -> {wp_after}")
                            # if bp_after > bp_before and captured is None:
                            #     print(f"GHOST BLACK PAWN CREATED: {bp_before} -> {bp_after}")
                            # if wp_after < wp_before - (1 if captured and captured.color == 'white' else 0):
                            #     print(f"WHITE PAWN DISAPPEARED: {wp_before} -> {wp_after}")

                            # print(f"Captured: {captured.__class__.__name__ if captured else 'none'}")
                            self.board.set_en_passant_true(gui_piece)

                        # Switch turn
                        self.next_player = 'white'
                        self.board.side_to_move = 'white'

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

                    else:
                        print("Black has no moves. Game over.")
                        self.game_over = True
                    




if __name__ == "__main__":
    main = MainPvAI()
    main.run()




