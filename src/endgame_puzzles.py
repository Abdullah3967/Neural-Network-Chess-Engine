import os
import sys
import time
import pygame
import chess

from constants import *
from board2 import Board as Board2
from game import Game
from move import Move
from piece import Pawn, Knight, Bishop, Rook, Queen, King


SRC = os.path.dirname(os.path.abspath(__file__))
CPPENGINE_PATH = os.path.join(SRC, "cppengine")
TB_PATH = r"C:\Users\Moham\Downloads\syzygy345"

os.environ["PATH"] = CPPENGINE_PATH + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, CPPENGINE_PATH)

import cpp_engine
from ai import find_best_move_cpp_nn, update_cpp_hash_history


AI_DELAY_MS = 550
SEARCH_DEPTH = 6
MAX_HALFMOVES = 200


PUZZLES = [
    # Curated demo positions: one tablebase conversion plus tactical mates
    # that the engine handles.
    {
        "title": "Queen vs Rook Technique",
        "goal": "A technical queen-versus-rook ending where precise conversion matters.",
        "fen": "6k1/8/6r1/8/4K3/3Q4/8/8 w - - 0 1",
    },
    {
        "title": "Knight Sacrifice",
        "goal": "A bold knight sacrifice that opens the king and leads to mate.",
        "fen": "4r1k1/1b3p1p/pp1p1Q2/4nN2/P1qB4/2P5/2P3rP/R2KR3 b Q - 0 1",
    },
    {
        "title": "Knight Checkmate",
        "goal": "A forcing attack where the knight delivers the final mating blow.",
        "fen": "r5k1/1b3pp1/4p3/pp1p2PB/nPqB1P1P/K1P4R/2P2Q2/3R4 b - - 0 1",
    },
    {
        "title": "Queen Sacrifice Smothered Mate",
        "goal": "A beautiful queen sacrifice that finishes in a smothered mate pattern.",
        "fen": "r1b1r2k/pp1n2p1/2p2p1p/q1P1N3/2Q1B3/1P6/PB3PPP/2R3K1 w - - 0 1",
    },
    {
        "title": "Lichess Mate Puzzle 7",
        "goal": "A direct attacking sequence with a decisive tactical finish.",
        "fen": "r2qrb1k/1b3Qp1/4p2B/p2pN3/2pPp3/P1p1P2P/1P3PP1/2KR3R w - - 0 1",
    },
    {
        "title": "Lichess Mate Puzzle 8",
        "goal": "A sharp mating net built from forcing checks and piece coordination.",
        "fen": "1rqb1rk1/4npp1/p1p5/P2ppPnQ/4P2N/2PP3R/B4P2/R5K1 w Q - 0 1",
    },
    {
        "title": "Advance And Breakthrough",
        "goal": "A sharp tactical position with advanced central pressure and kingside tension.",
        "fen": "r1bqk2r/2ppb1p1/n3P2p/8/2B1nP2/4P3/1PPP3P/RNBQK1NR w KQkq - 0 10",
    },
    {
        "title": "Back Rank Storm",
        "goal": "A forcing attack where precise move order should decide the game quickly.",
        "fen": "4r2k/1Bq2rbp/6p1/p1p1n3/P2p2n1/1P1N1N2/6P1/B1Q1RRK1 b - - 0 31",
    },
]


PIECE_MAP = {
    "p": Pawn,
    "n": Knight,
    "b": Bishop,
    "r": Rook,
    "q": Queen,
    "k": King,
}


class EndgamePuzzlesGUI:
    def __init__(self):
        # Reuse the same Syzygy path as the main engine so tablebase demos
        # behave consistently with the rest of the project.
        ok = cpp_engine.init_tb(TB_PATH)
        largest = cpp_engine.tb_largest()
        print(f"TB init: {'OK' if ok else 'FAILED'}")
        print(f"TB largest: {largest}")
        if largest == 0:
            raise RuntimeError("No tablebases loaded")

        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Endgame Puzzles")

        self.board = Board2()
        self.gui = Game()
        self.gui.board = self.board

        self.file_letters = "abcdefgh"
        self.puzzle_index = 0
        self.auto_play = True
        self.next_player = "white"
        self.game_over = False
        self.game_result = None
        self.halfmove_count = 0
        self.mode = "menu"
        self.selected_index = 0
        self.font_title = pygame.font.SysFont("georgia", 30, bold=True)
        self.font_body = pygame.font.SysFont("georgia", 20)
        self.font_small = pygame.font.SysFont("georgia", 16)
        self.menu_rects = []

    def sq_name(self, row, col):
        return self.file_letters[col] + str(8 - row)

    def clear_board(self):
        # Reset the GUI board to an empty position before loading a custom FEN.
        for r in range(8):
            for c in range(8):
                self.board.squares[r][c].piece = None

        self.board.castling_rights = {
            "white": {"K": False, "Q": False},
            "black": {"K": False, "Q": False},
        }
        self.board.en_passant_file = None
        self.board.last_move = None
        self.board.position_history = []

    def draw_menu(self):
        self.screen.fill((225, 229, 235))

        # soft panel background
        pygame.draw.rect(self.screen, (236, 239, 243), pygame.Rect(12, 12, WIDTH - 24, HEIGHT - 24), border_radius=24)
        pygame.draw.rect(self.screen, (198, 205, 216), pygame.Rect(12, 12, WIDTH - 24, HEIGHT - 24), width=2, border_radius=24)

        header_rect = pygame.Rect(24, 20, WIDTH - 48, 122)
        pygame.draw.rect(self.screen, (86, 100, 122), header_rect, border_radius=18)
        pygame.draw.rect(self.screen, (163, 180, 202), header_rect, width=2, border_radius=18)

        for i in range(6):
            shade = 92 + i * 10
            pygame.draw.rect(
                self.screen,
                (shade, shade + 10, shade + 18),
                pygame.Rect(header_rect.x + 10 + i * 22, header_rect.y + 10, 12, header_rect.height - 20),
                border_radius=6,
            )

        title = self.font_title.render("Engine Puzzle Showcase", True, (246, 248, 251))
        self.screen.blit(title, (48, 38))

        subtitle = self.font_body.render(
            "Select a curated demo puzzle and watch the engine play it out move by move.",
            True,
            (226, 232, 240),
        )
        self.screen.blit(subtitle, (48, 78))

        controls = self.font_small.render(
            "Click a card or press 1-8. During a puzzle: R replay, A auto-play, M menu.",
            True,
            (209, 218, 229),
        )
        self.screen.blit(controls, (48, 108))

        count_badge = pygame.Rect(WIDTH - 180, 42, 108, 42)
        pygame.draw.rect(self.screen, (227, 233, 240), count_badge, border_radius=12)
        pygame.draw.rect(self.screen, (150, 166, 188), count_badge, width=2, border_radius=12)
        count_text = self.font_small.render(f"{len(PUZZLES)} puzzles", True, (73, 84, 99))
        self.screen.blit(count_text, (count_badge.x + 18, count_badge.y + 12))

        if self.game_result:
            badge_rect = pygame.Rect(WIDTH - 380, 42, 180, 42)
            pygame.draw.rect(self.screen, (222, 237, 226), badge_rect, border_radius=12)
            pygame.draw.rect(self.screen, (115, 154, 126), badge_rect, width=2, border_radius=12)
            result_text = self.font_small.render(
                f"Last: {self.game_result.replace('_', ' ')}",
                True,
                (46, 96, 58),
            )
            self.screen.blit(result_text, (badge_rect.x + 16, badge_rect.y + 12))

        self.menu_rects = []
        start_y = 172
        row_h = 70
        width = WIDTH - 80
        for idx, puzzle in enumerate(PUZZLES):
            rect = pygame.Rect(40, start_y + idx * row_h, width, 56)
            selected = idx == self.selected_index
            shadow = rect.move(0, 4)
            pygame.draw.rect(self.screen, (190, 196, 205), shadow, border_radius=14)
            fill = (241, 245, 250) if selected else (252, 250, 246)
            border = (129, 152, 184) if selected else (184, 189, 198)
            accent = (111, 147, 194) if selected else (187, 151, 107)
            pygame.draw.rect(self.screen, fill, rect, border_radius=14)
            pygame.draw.rect(self.screen, accent, pygame.Rect(rect.x, rect.y, 10, rect.height), border_radius=14)
            pygame.draw.rect(self.screen, border, rect, width=2, border_radius=14)

            label = f"{idx + 1}. {puzzle['title']}"
            title_surf = self.font_body.render(label, True, (48, 58, 70))
            goal_surf = self.font_small.render(puzzle["goal"], True, (105, 112, 122))
            tag_rect = pygame.Rect(rect.right - 66, rect.y + 13, 42, 28)
            pygame.draw.rect(self.screen, (231, 236, 243), tag_rect, border_radius=10)
            pygame.draw.rect(self.screen, border, tag_rect, width=1, border_radius=10)
            tag_text = self.font_small.render(str(idx + 1), True, (74, 84, 100))
            self.screen.blit(title_surf, (rect.x + 24, rect.y + 8))
            self.screen.blit(goal_surf, (rect.x + 24, rect.y + 31))
            self.screen.blit(tag_text, (tag_rect.x + 15, tag_rect.y + 6))
            self.menu_rects.append(rect)


    def draw_result_overlay(self):
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 90))
        self.screen.blit(overlay, (0, 0))

        box = pygame.Rect(90, 220, WIDTH - 180, 140)
        pygame.draw.rect(self.screen, (248, 245, 239), box, border_radius=14)
        pygame.draw.rect(self.screen, (90, 110, 140), box, width=2, border_radius=14)

        title = self.font_title.render("Puzzle Finished", True, (35, 35, 35))
        result = self.font_body.render(
            self.game_result.replace("_", " ").title() if self.game_result else "",
            True,
            (20, 90, 40),
        )
        controls = self.font_small.render(
            "Press M for menu or R to replay this puzzle.",
            True,
            (90, 90, 90),
        )

        self.screen.blit(title, (box.x + 24, box.y + 18))
        self.screen.blit(result, (box.x + 24, box.y + 62))
        self.screen.blit(controls, (box.x + 24, box.y + 102))

    def start_selected_puzzle(self):
        self.puzzle_index = self.selected_index
        self.load_puzzle(self.puzzle_index)
        self.mode = "puzzle"

    def load_puzzle(self, index):
        # Parse a puzzle FEN directly into the lightweight GUI board so the
        # engine and the visual board start from exactly the same position.
        puzzle = PUZZLES[index]
        fen = puzzle["fen"]
        self.clear_board()

        board_part, side_part, castling_part, ep_part, *_ = (fen.split() + ["-", "-", "0", "1"])[:6]
        rows = board_part.split("/")

        for r, row_str in enumerate(rows):
            c = 0
            for ch in row_str:
                if ch.isdigit():
                    c += int(ch)
                    continue

                color = "white" if ch.isupper() else "black"
                cls = PIECE_MAP[ch.lower()]
                piece = cls(color)
                piece.moved = True
                self.board.squares[r][c].piece = piece
                c += 1

        self.board.castling_rights = {
            "white": {"K": "K" in castling_part, "Q": "Q" in castling_part},
            "black": {"K": "k" in castling_part, "Q": "q" in castling_part},
        }
        self.board.en_passant_file = None if ep_part == "-" else (ord(ep_part[0]) - ord("a"))

        self.next_player = "white" if side_part == "w" else "black"
        self.board.side_to_move = self.next_player
        self.board.position_history = [self.board.get_position_key()]
        self.board.cpp_hash_history = []
        # Keep the Python-side and C++-side repetition histories aligned,
        # matching how the main playing GUI updates hash history.
        update_cpp_hash_history(self.board)
        self.game_over = False
        self.game_result = None
        self.halfmove_count = 0
        pygame.display.set_caption(f"Endgame Puzzles - {puzzle['title']}")

        print(f"\nLoaded: {puzzle['title']}")

        if self.auto_play:
            self.schedule_next_ai_move()

    def schedule_next_ai_move(self):
        if not self.game_over:
            pygame.time.set_timer(pygame.USEREVENT, AI_DELAY_MS, loops=1)

    def current_terminal_result(self):
        # Prefer python-chess for terminal-state detection because it handles
        # checkmate/stalemate/legal-move exhaustion more reliably for puzzles.
        try:
            probe = chess.Board(self.board.to_fen())
            if probe.is_checkmate():
                winner = "black" if probe.turn == chess.WHITE else "white"
                return f"{winner}_wins"
            if probe.is_stalemate():
                return "stalemate"
            if probe.is_insufficient_material():
                return "draw_insufficient_material"
        except Exception:
            pass

        return self.board.is_game_over()

    def apply_ai_move(self):
        self.board.side_to_move = self.next_player

        pre_result = self.current_terminal_result()
        if pre_result:
            self.finish_puzzle(pre_result)
            return

        # use the experimental C++ search path so the puzzle is solved by nn engine
        t0 = time.perf_counter()
        result = find_best_move_cpp_nn(self.board, depth=SEARCH_DEPTH)
        ms = (time.perf_counter() - t0) * 1000.0

        if result is None:
            self.finish_puzzle("no_move")
            return

        if len(result) == 5:
            init_r, init_c, fin_r, fin_c, promo = result
        else:
            init_r, init_c, fin_r, fin_c = result
            promo = None

        gui_initial_sq = self.board.squares[init_r][init_c]
        gui_final_sq = self.board.squares[fin_r][fin_c]
        gui_piece = gui_initial_sq.piece
        target_piece = gui_final_sq.piece

        if gui_piece is None:
            self.finish_puzzle("invalid_no_piece")
            return

        # Convert the engine move back into the GUI-board Move type so the
        # lightweight board can update piece placement and last-move markers.
        move_obj = Move(gui_initial_sq, gui_final_sq, promotion=promo)
        from_sq = self.sq_name(init_r, init_c)
        to_sq = self.sq_name(fin_r, fin_c)
        piece_name = gui_piece.__class__.__name__
        tag = "TB-like" if ms <= 5.0 else "search"

        self.board.apply_move(gui_piece, move_obj)
        self.board.set_en_passant_true(gui_piece)
        self.board.last_move = move_obj
        update_cpp_hash_history(self.board)
        self.halfmove_count += 1

        if target_piece:
            print(f"{self.next_player:5s}: {piece_name} {from_sq} captures on {to_sq}  {ms:6.2f} ms [{tag}]")
        else:
            print(f"{self.next_player:5s}: {piece_name} {from_sq} -> {to_sq}  {ms:6.2f} ms [{tag}]")

        result = self.current_terminal_result()
        if result:
            self.finish_puzzle(result)
            return

        # Prevent a broken puzzle from looping forever if no terminal state is
        # reached within a sensible number of half-moves.
        if self.halfmove_count >= MAX_HALFMOVES:
            self.finish_puzzle("move_cap")
            return

        self.next_player = "black" if self.next_player == "white" else "white"
        self.board.side_to_move = self.next_player
        if self.auto_play:
            self.schedule_next_ai_move()

    def finish_puzzle(self, result):
        self.game_over = True
        self.game_result = result
        self.mode = "result"
        print(f"Finished: {PUZZLES[self.puzzle_index]['title']} -> {result}")

    def reload_puzzle(self):
        self.load_puzzle(self.puzzle_index)

    def run(self):
        clock = pygame.time.Clock()

        while True:
            if self.mode == "menu":
                self.draw_menu()
            else:
                self.gui.show_background(self.screen)
                self.gui.show_last_move(self.screen)
                self.gui.show_moves(self.screen)
                self.gui.show_pieces(self.screen)
                self.gui.show_hover(self.screen)
                if self.mode == "result":
                    self.draw_result_overlay()

            pygame.display.update()
            clock.tick(60)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.USEREVENT and self.mode == "puzzle" and not self.game_over and self.auto_play:
                    self.apply_ai_move()
                elif event.type == pygame.KEYDOWN:
                    if self.mode == "menu":
                        if pygame.K_1 <= event.key <= pygame.K_9:
                            idx = event.key - pygame.K_1
                            if idx < len(PUZZLES):
                                self.selected_index = idx
                                self.start_selected_puzzle()
                        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            self.start_selected_puzzle()
                        elif event.key == pygame.K_DOWN:
                            self.selected_index = (self.selected_index + 1) % len(PUZZLES)
                        elif event.key == pygame.K_UP:
                            self.selected_index = (self.selected_index - 1) % len(PUZZLES)
                    elif event.key == pygame.K_n and not self.game_over:
                        self.apply_ai_move()
                    elif event.key == pygame.K_a:
                        self.auto_play = not self.auto_play
                        print(f"Auto-play {'enabled' if self.auto_play else 'disabled'}")
                        if self.auto_play and not self.game_over and self.mode == "puzzle":
                            self.schedule_next_ai_move()
                    elif event.key == pygame.K_r:
                        self.reload_puzzle()
                    elif event.key == pygame.K_m:
                        self.mode = "menu"
                        pygame.display.set_caption("Endgame Puzzles")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.mode == "menu":
                    for idx, rect in enumerate(self.menu_rects):
                        if rect.collidepoint(event.pos):
                            self.selected_index = idx
                            self.start_selected_puzzle()
                            break


if __name__ == "__main__":
    app = EndgamePuzzlesGUI()
    app.run()
