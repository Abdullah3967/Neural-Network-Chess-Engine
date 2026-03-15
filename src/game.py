import pygame
from constants import *
from board2 import Board
from dragger import Dragger
from config import Config
from square import Square

class Game:
    def __init__(self):
        self.next_player='white'
        self.hovered_sqaure=None
        self.board =Board()
        self.dragger = Dragger()
        self.config=Config()

    def show_background(self, surface):
        theme=self.config.theme
        for row in range(ROWS):
            for col in range(COLS):
                #color
                color=theme.bg.light if (row+col)%2 ==0 else theme.bg.dark
                rectangle = (col * square_size, row * square_size, square_size, square_size)
                pygame.draw.rect(surface, color, rectangle)
                # row cord
                if col==0:
                    color=theme.bg.dark if row%2==0 else theme.bg.light
                    label=self.config.font.render(str(ROWS-row),1,color)
                    label_pos=(5,5+row*square_size)
                    surface.blit(label,label_pos)
                if row==7:
                    color=theme.bg.dark if (row+col) %2 ==0 else theme.bg.light
                    label=self.config.font.render(Square.get_alphacol(col),1,color)
                    label_pos=(col * square_size + square_size-20,HEIGHT-20)
                    surface.blit(label,label_pos)

    
    def show_pieces(self,surface):
        for row in range(ROWS):
            for col in range(COLS):
                if self.board.squares[row][col].has_piece():
                 piece=self.board.squares[row][col].piece

                 #all pieces expcept dragger piece
                 if piece is not self.dragger.piece:
                    piece.set_texture(size=80)
                    img=pygame.image.load(piece.texture)
                    img_centre=col*square_size + square_size // 2 , row * square_size + square_size // 2
                    piece.texture_rect = img.get_rect(center=img_centre)
                    surface.blit(img ,piece.texture_rect)


                    
    def show_endgame_pieces(self, surface, board_override=None):
            """
            Draw pieces for a custom board (for testing endgame positions).
            If board_override is None, defaults to self.board.
            """
            board_to_draw = board_override if board_override else self.board

            for row in range(ROWS):
                for col in range(COLS):
                    square = board_to_draw.squares[row][col]
                    if square.has_piece():
                        piece = square.piece

                        # Only draw normally (ignore dragger piece)
                        if piece is not getattr(self.dragger, "piece", None):
                            piece.set_texture(size=80)
                            img = pygame.image.load(piece.texture)
                            img_centre = col * square_size + square_size // 2, row * square_size + square_size // 2
                            piece.texture_rect = img.get_rect(center=img_centre)
                            surface.blit(img, piece.texture_rect)

    def show_moves(self,surface):
        theme=self.config.theme
        if self.dragger.dragging:
            piece =self.dragger.piece
            for move in piece.moves:
                #highlight moves
                color= theme.moves.light if move.final.row + move.final.col % 2==0 else theme.moves.dark
                rect= (move.final.col *square_size , move.final.row*square_size ,square_size,square_size)
                pygame.draw.rect(surface,color,rect)

    def show_last_move(self,surface):
        theme=self.config.theme
        if self.board.last_move:
            initial=self.board.last_move.initial
            final=self.board.last_move.final

            for pos in  [initial,final]:
                
                color=theme.trace.light if (pos.row+pos.col)%2==0 else theme.trace.dark
               
                rect=(pos.col * square_size , pos.row * square_size ,square_size,square_size)

                # blit 
                pygame.draw.rect(surface,color,rect)

    def show_hover(self,surface):
        if self.hovered_sqaure:
            color=(180,180,180) 

               
            rect=(self.hovered_sqaure.col * square_size , self.hovered_sqaure.row * square_size ,square_size,square_size)

             
            pygame.draw.rect(surface,color,rect,width=3)




    def next_turn(self):
        self.next_player='white' if self.next_player == 'black' else 'black'

    def set_hover(self,row,col):
        self.hovered_sqaure = self.board.squares[row][col]                          
    
    def change_theme(self):
        self.config.change_theme()

    def play_sound(self,captured=False):
        if captured:
            self.config.capture_sound.play()
        else:
            self.config.move_sound.play()
    
    def reset(self):
        self.__init__()


