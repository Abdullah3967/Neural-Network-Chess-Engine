import pygame
import sys



from constants import *
from game import Game
from square import Square
from move import Move
from ai import find_best_move

# testing purposes
class Main:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption('Chess')
        self.game = Game()

    def mainloop(self):
        game = self.game
        screen = self.screen
        dragger = self.game.dragger
        board = self.game.board
        game_over = None

        # --- GAME MODES ---
        PVP = 0
        PVAI = 1
        game_mode = PVP
        # ------------------

        while True:
            game.show_background(screen)
            game.show_last_move(screen)
            game.show_moves(screen)
            game.show_pieces(screen)
            game.show_hover(screen)

            if dragger.dragging:
                dragger.update_blit(screen)

            for event in pygame.event.get():

                # CLICK
                if event.type == pygame.MOUSEBUTTONDOWN:
                    dragger.update_mouse(event.pos)
                    clicked_row = dragger.mouseY // square_size
                    clicked_col = dragger.mouseX // square_size

                    if board.squares[clicked_row][clicked_col].has_piece():
                        piece = board.squares[clicked_row][clicked_col].piece
                        if piece.color == game.next_player:
                            board.calculate_moves(piece, clicked_row, clicked_col, bool=True)

                            dragger.save_initial(event.pos)
                            dragger.drag_piece(piece)

                            game.show_background(screen)
                            game.show_last_move(screen)
                            game.show_moves(screen)
                            game.show_pieces(screen)


                        

                # MOUSE MOTION
                elif event.type == pygame.MOUSEMOTION:
                    motion_row = event.pos[1] // square_size
                    motion_col = event.pos[0] // square_size
                    game.set_hover(motion_row, motion_col)

                    if dragger.dragging:
                        dragger.update_mouse(event.pos)
                        game.show_background(screen)
                        game.show_last_move(screen)
                        game.show_moves(screen)
                        game.show_pieces(screen)
                        game.show_hover(screen)
                        dragger.update_blit(screen)

                # RELEASE CLICK
                elif event.type == pygame.MOUSEBUTTONUP:
                    if dragger.dragging:
                        dragger.update_mouse(event.pos)
                        released_row = dragger.mouseY // square_size
                        released_col = dragger.mouseX // square_size

                        initial = Square(dragger.initial_row, dragger.initial_col)
                        final = Square(released_row, released_col)
                        move = Move(initial, final)

                        if game_over is None and board.valid_move(dragger.piece, move):
                            captured = board.squares[released_row][released_col].has_piece()
                            board.move(dragger.piece, move)
                            board.set_en_passant_true(dragger.piece)
                            dragger.undrag_piece()

                            game.play_sound(captured)
                            game.show_background(screen)
                            game.show_last_move(screen)
                            game.show_pieces(screen)
                            pygame.display.update()

                            result = board.is_game_over()
                            if result:
                                game_over = result
                                print(f"Game Over: {game_over}")
                            else:
                                game.next_turn()

                                # Trigger AI only in PVAI mode
                                if game_mode == PVAI:
                                    pygame.event.post(pygame.event.Event(pygame.USEREVENT))

                        dragger.undrag_piece()

                # ---- AI TURN ----
                elif event.type == pygame.USEREVENT and game_over is None:
                    if game_mode == PVAI and game.next_player == 'black':
                        print("AI is thinking...")
                        ai_move = find_best_move(board, 'black', depth=2)
                        print(f"AI selected: {ai_move}")

                        if ai_move:
                            ai_piece, ai_move_obj = ai_move
                            board.move(ai_piece, ai_move_obj)
                            ai_piece.moves = []

                            # Recalculate moves for AI piece
                            for r in range(8):
                                for c in range(8):
                                    if board.squares[r][c].piece == ai_piece:
                                        # board.calculate_moves(ai_piece, r, c, bool=True)
                                        board.ai_calculate_moves(ai_piece, r, c, bool=True)

                                        break

                        if ai_move_obj in ai_piece.moves:
                                ai_captured = board.squares[ai_move_obj.final.row][ai_move_obj.final.col].has_piece()
                                board.move(ai_piece, ai_move_obj)
                                board.set_en_passant_true(ai_piece)

                                game.play_sound(ai_captured)
                                game.show_background(screen)
                                game.show_last_move(screen)
                                game.show_pieces(screen)
                                pygame.display.update()

                                result = board.is_game_over()
                                if result:
                                    game_over = result
                                    print(f"Game Over: {game_over}")
                                else:
                                    game.next_turn()
                


                # KEY PRESS — theme / reset / mode switch
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        game.change_theme()

                    if event.key == pygame.K_r:
                        game.reset()
                        game = self.game
                        dragger = self.game.dragger
                        board = self.game.board
                        game_over = None

                    # MODE SELECT
                    if event.key == pygame.K_1:
                        game_mode = PVAI
                        print("Mode: Player vs AI (AI = Black)")

                    if event.key == pygame.K_2:
                        game_mode = PVP
                        print("Mode: Player vs Player")

                elif event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            pygame.display.update()


main = Main()
main.mainloop()







