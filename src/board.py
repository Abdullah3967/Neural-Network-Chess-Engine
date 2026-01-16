from constants import *
from square import Square
from piece import *
from move import Move
import copy
from sound import Sound
import os

class Board:
    
           
   
    def __init__(self):
        # Creates an 8x8 grid filled with 0
        self.squares = [[0 for _ in range(COLS)] for _ in range(ROWS)]
        self.last_move=None
        self._create()
        self._add_pieces('white')
        self._add_pieces('black')
    
   

   





    def move(self,piece,move,testing=False):
        initial=move.initial
        final=move.final
        en_passant_empty=self.squares[final.row][final.col].isempty()
        
        #console board move update
        self.squares[initial.row][initial.col].piece=None
        self.squares[final.row][final.col].piece=piece
        


         

        #pawn promotion
        if isinstance(piece,Pawn):
            #en passant capture
            difference=final.col-initial.col
            if difference!=0 and en_passant_empty:
                self.squares[initial.row][initial.col+difference].piece=None
                self.squares[final.row][final.col].piece=piece
                if not testing:
                    sound=Sound(
                        os.path.join('assets/sounds/capture.wav')
                    )
                    sound.play()

            #pawn enpassant
            

            else:
                self.check_promotion(piece,final)

             

        # king castling
        if isinstance(piece,King):
            if self.castling(initial,final) and not testing:
                diff=final.col-initial.col
                rook=piece.left_rook if (diff <0) else piece.right_rook
                self.move(rook,rook.moves[-1])


        piece.moved=True

        #clear valid moves
        piece.clear_moves()

        self.last_move=move
        
    

    def valid_move(self,piece,move):
        return move in piece.moves
     
    # def apply_move(self, piece, move):
    #     captured = None

    #     # en passant capture
    #     if isinstance(piece, Pawn) and move.final.col != move.initial.col and self.squares[move.final.row][move.final.col].isempty():
    #         captured = self.squares[move.initial.row][move.final.col].piece
    #         self.squares[move.initial.row][move.final.col].piece = None
    #     else:
    #         captured = self.squares[move.final.row][move.final.col].piece

    #     prev_moved = piece.moved
    #     prev_last = self.last_move

    #     self.move(piece, move)

    #     return captured, prev_moved, prev_last


    
    
    # def undo_move(self, piece, move, captured, prev_moved, prev_last, en_passant=False):
    #     # move piece back to initial square
    #     self.squares[move.initial.row][move.initial.col].piece = piece
    #     # remove from final square
    #     self.squares[move.final.row][move.final.col].piece = None

    #     piece.moved = prev_moved
    #     self.last_move = prev_last

    #     if en_passant and captured:
    #         # restore captured pawn to the correct square
    #         self.squares[move.initial.row][move.final.col].piece = captured
    #     elif captured:
    #         # normal capture
    #         self.squares[move.final.row][move.final.col].piece = captured

    def apply_move(self, piece, move):
        captured = None
        moved_pieces = {}  # store original positions & moved flags

        # Track moved flags for all pieces involved
        moved_pieces[piece] = piece.moved

        # Handle castling
        if isinstance(piece, King) and abs(move.final.col - move.initial.col) == 2:
            rook = piece.left_rook if move.final.col < move.initial.col else piece.right_rook
            moved_pieces[rook] = rook.moved
            rook_initial_col = 0 if rook == piece.left_rook else 7
            rook_final_col = move.final.col + 1 if rook == piece.left_rook else move.final.col - 1
            self.squares[move.initial.row][rook_final_col].piece = rook
            self.squares[move.initial.row][rook_initial_col].piece = None
            rook.moved = True

        # Handle en passant
        if isinstance(piece, Pawn) and move.final.col != move.initial.col and self.squares[move.final.row][move.final.col].isempty():
            captured = self.squares[move.initial.row][move.final.col].piece
            self.squares[move.initial.row][move.final.col].piece = None
        else:
            captured = self.squares[move.final.row][move.final.col].piece

        prev_moved = piece.moved
        prev_last = self.last_move

        self.squares[move.final.row][move.final.col].piece = piece
        if isinstance(piece, King):
            if piece.color == 'white':
                self.white_king_pos = (move.final.row, move.final.col)
            else:
                self.black_king_pos = (move.final.row, move.final.col)
        self.squares[move.initial.row][move.initial.col].piece = None
        piece.moved = True
        self.last_move = move

        return captured, prev_moved, prev_last, moved_pieces
    
    def undo_move(self, piece, move, captured, prev_moved, prev_last, moved_pieces=None):
        # Restore all pieces’ moved flags & positions
        if moved_pieces:
            for p, prev_flag in moved_pieces.items():
                p.moved = prev_flag
                # restore positions only for castling rooks
                if isinstance(p, Rook) or isinstance(p, King):
                    for r in range(8):
                        for c in range(8):
                            if self.squares[r][c].piece == p and (r, c) != (move.initial.row, move.initial.col):
                                self.squares[r][c].piece = None
                    self.squares[move.initial.row][move.initial.col].piece = p

        # Undo main move
        self.squares[move.initial.row][move.initial.col].piece = piece
        if isinstance(piece, King):
            if piece.color == 'white':
                self.white_king_pos = (move.initial.row, move.initial.col)
            else:
                self.black_king_pos = (move.initial.row, move.initial.col)
        self.squares[move.final.row][move.final.col].piece = captured
        piece.moved = moved_pieces[piece] if moved_pieces else prev_moved
        self.last_move = prev_last






        

    def check_promotion(self,piece,final):
        if final.row ==0 or final.row==7: #is pawn on row 0 or 7
          self.squares[final.row][final.col].piece=Queen(piece.color)
    
    def castling(self,initial,final):
        return abs(initial.col-final.col)== 2
    
   
    
    def set_en_passant_true(self,piece):
        if not isinstance(piece,Pawn):
            return
        for row in range(ROWS):
          for col in range(COLS):
              if isinstance(self.squares[row][col].piece,Pawn):
                  self.squares[row][col].piece.en_passant=False
        piece.en_passant=True          

              


    



    

    
    # def in_check(self,piece,move):
    #     tmp_piece=copy.deepcopy(piece)
    #     tmp_board =copy.deepcopy(self)
    #     tmp_board.move(tmp_piece,move,testing=True)
    #     for row in range(ROWS):
    #         for col in range(COLS):
    #             if tmp_board.squares[row][col].has_rival_piece(piece.color):
    #                 p= tmp_board.squares[row][col].piece
    #                 tmp_board.calculate_moves(p,row,col,bool=False)
    #                 for m in p.moves:
    #                     if isinstance(m.final.piece,King):
    #                         return True
    #     return False

    def in_check(self, piece, move):
        tmp_board = copy.deepcopy(self)
        
        # get the piece on tmp board
        tmp_piece = tmp_board.squares[move.initial.row][move.initial.col].piece
        
        # perform the move
        tmp_board.move(tmp_piece, move, testing=True)
        
        # find the king on tmp board
        king = tmp_board.white_king if piece.color == 'white' else tmp_board.black_king
        king_row = king_col = None
        for r in range(ROWS):
            for c in range(COLS):
                if tmp_board.squares[r][c].piece == king:
                    king_row = r
                    king_col = c
                    break
            if king_row is not None:
                break
        
        # check if any rival attacks king's square
        for r in range(ROWS):
            for c in range(COLS):
                if tmp_board.squares[r][c].has_rival_piece(piece.color):
                    rival = tmp_board.squares[r][c].piece
                    tmp_board.calculate_moves(rival, r, c, bool=False)
                    for m in rival.moves:
                        if m.final.row == king_row and m.final.col == king_col:
                            return True
        return False

   


    #new function
    def is_checkmate(self, color):

        king = self.white_king if color == 'white' else self.black_king

        # locate king square
        king_square = None
        for row in range(ROWS):
            for col in range(COLS):
                if self.squares[row][col].piece == king:
                    king_square = self.squares[row][col]
                    break
            if king_square:
                break

        # king not in check? -> not mate
        if not self.in_check(king, Move(king_square, king_square)):
            return False

        # if ANY legal move exists -> not mate
        for row in range(ROWS):
            for col in range(COLS):
                piece = self.squares[row][col].piece
                if piece and piece.color == color:

                    piece.moves.clear()
                    self.calculate_moves(piece, row, col, bool=True)

                    for move in piece.moves:
                        if not self.in_check(piece, move):
                            return False

        # king in check AND no legal moves -> checkmate
        return True

    

    def is_stalemate(self, color):
    # get correct king
        king = self.white_king if color == 'white' else self.black_king

    # find king square
        king_square = None
        for row in range(ROWS):
            for col in range(COLS):
                if self.squares[row][col].piece == king:
                    king_square = self.squares[row][col]
                    break
            if king_square:
                break

    # if king is in check → NOT stalemate
        if self.in_check(king, Move(king_square, king_square)):
            return False

    # check all pieces of this color for legal moves
        for row in range(ROWS):
            for col in range(COLS):
                piece = self.squares[row][col].piece

                if piece and piece.color == color:
                    piece.moves.clear()

                # calculate moves for this piece
                    self.calculate_moves(piece, row, col, bool=True)

                # test each move to see if it leaves king safe
                    for move in piece.moves:
                        if not self.in_check(piece, move):
                            return False  # at least one legal move exists

    # no legal moves & king NOT in check → stalemate
        return True
    
    def is_game_over(self):
        if self.is_checkmate('white'):
            return "black_wins"

        if self.is_checkmate('black'):
            return "white_wins"

        if self.is_stalemate('white') or self.is_stalemate('black'):
            return "stalemate"

        return None


    
                    
                
                 

    def calculate_moves(self, piece, row, col,bool=True):

        #calculate all valid moves of a piece in a position
        def pawn_moves():

            steps = 1 if piece.moved else 2 #has pawn moved
            #vertical moves
            start = row + piece.direction
            end = row + (piece.direction * (1 + steps))
            for possible_move_row in range(start, end, piece.direction):
                if Square.in_range(possible_move_row):
                    if self.squares[possible_move_row][col].isempty():
                        initial = Square(row, col)
                        final = Square(possible_move_row, col)
                        move = Move(initial, final)
                        # check if move puts king in check
                        if bool:
                            if not self.in_check(piece,move):
                                piece.add_move(move)
                        else:
                            piece.add_move(move)

                    else:
                        break
                else:
                    break

            #diagonal moves
            possible_move_row = row + piece.direction
            possible_move_cols = [col-1, col+1]
            for possible_move_col in possible_move_cols:
                if Square.in_range(possible_move_row, possible_move_col):
                    if self.squares[possible_move_row][possible_move_col].has_rival_piece(piece.color):
                        inital = Square(row, col)
                        final_piece=self.squares[possible_move_row][possible_move_col].piece
                        final = Square(possible_move_row, possible_move_col,final_piece)
                        move = Move(inital, final)
                        if bool:
                            if not self.in_check(piece,move):
                                piece.add_move(move)
                        else:
                            piece.add_move(move)
            #enpassant
            r=3 if piece.color=='white' else 4
            fr=2 if piece.color=='white' else 5
            #left enpassant
            if Square.in_range(col-1)and row==r:
                if self.squares[row][col-1].has_rival_piece(piece.color):
                    p=self.squares[row][col-1].piece
                    if isinstance(p,Pawn) and p.en_passant:
                        
                        initial = Square(row, col)
                        final_piece=p
                        final = Square(fr,col-1,final_piece)
                        move = Move(initial, final)
                        if bool:
                            if not self.in_check(piece,move):
                                piece.add_move(move)
                        else:
                            piece.add_move(move)
            #right en passant
            if Square.in_range(col+1)and row==r:
                if self.squares[row][col+1].has_rival_piece(piece.color):
                    p=self.squares[row][col+1].piece
                    if isinstance(p,Pawn) and p.en_passant:
                        
                        initial = Square(row, col)
                        final_piece=p
                        final = Square(fr,col+1,final_piece)
                        move = Move(initial, final)
                        if bool:
                            if not self.in_check(piece,move):
                                piece.add_move(move)
                        else:
                            piece.add_move(move)
                            


                            

        def knight_moves():
            possible_moves = [
                (row-2 , col+1),
                (row-1 , col+2),
                (row+1 , col+2),
                (row+2 , col+1),
                (row+2 , col-1),
                (row+1 , col-2),
                (row-1 , col-2),
                (row-2 , col-1),
            ]
            for possible_move in possible_moves:
                possible_move_row, possible_move_col = possible_move
                if Square.in_range(possible_move_row, possible_move_col):
                    if self.squares[possible_move_row][possible_move_col].isempty_or_rival(piece.color):
                        #new move squares
                        initial = Square(row, col)
                        final_piece=self.squares[possible_move_row][possible_move_col].piece
                        final = Square(possible_move_row, possible_move_col,final_piece)
                        #move
                        move = Move(initial, final)
                        
                        if not bool or not self.in_check(piece, move):
                          piece.add_move(move)    

        def straight_line_moves(incrs):
            for incr in incrs:
                row_incr, col_incr = incr
                possible_move_row = row + row_incr
                possible_move_col = col + col_incr

                while True:
                    if Square.in_range(possible_move_row, possible_move_col):
                        # create squares of the possible new move
                        initial = Square(row, col)
                        final_piece = self.squares[possible_move_row][possible_move_col].piece
                        final = Square(possible_move_row, possible_move_col, final_piece)
                        # create a possible new move
                        move = Move(initial, final)

                        # empty = continue looping
                        if self.squares[possible_move_row][possible_move_col].isempty():
                            # check potential checks
                            if bool:
                                if not self.in_check(piece, move):
                                    # append new move
                                    piece.add_move(move)
                            else:
                                # append new move
                                piece.add_move(move)

                        # has enemy piece = add move + break
                        elif self.squares[possible_move_row][possible_move_col].has_rival_piece(piece.color):
                            # check potencial checks
                            if bool:
                                if not self.in_check(piece, move):
                                    # append new move
                                    piece.add_move(move)
                            else:
                                # append new move
                                piece.add_move(move)
                            break

                        # has team piece = break
                        elif self.squares[possible_move_row][possible_move_col].has_team_piece(piece.color):
                            break

                    # not in range
                    else:
                        break

                    # incrementing incrs
                    possible_move_row = possible_move_row + row_incr
                    possible_move_col = possible_move_col + col_incr

        def king_moves():
          adjs=[
              (row-1,col+0),
              (row-1,col+1),
              (row+0,col+1),
              (row+1,col+1),
              (row+1,col+0),
              (row+1,col-1),
              (row+0,col-1),
              (row-1,col-1),
          ]
          for possible_move in adjs:
              possible_move_row,possible_move_col=possible_move

              if Square.in_range(possible_move_row,possible_move_col):
                  if self.squares[possible_move_row][possible_move_col].isempty_or_rival(piece.color):
                      initial=Square(row,col)
                      final=Square(possible_move_row,possible_move_col)
                      move=Move(initial,final)
                      if bool:
                            if not self.in_check(piece,move):
                                piece.add_move(move)
                                
                      else:
                            piece.add_move(move)
            #castling moves
          if not piece.moved: #if king hasnt moved only then we castle
              left_rook=self.squares[row][0].piece
              if isinstance(left_rook , Rook):
                  if not left_rook.moved:
                      for column in range(1,4):
                          if self.squares[row][column].has_piece():
                              break #if there is a piece between king and queen rook we cant castle
                          if column==3:
                              piece.left_rook=left_rook
                              #rook moves
                              initial=Square(row,0)
                              final=Square(row,3)#rook moves 3
                              move_rook = Move(initial,final)
                              

                              #king move
                              initial=Square(row,col)
                              final=Square(row,2)#king moves 2
                              move_king = Move(initial,final)
                              
                              if bool:
                                  if not self.in_check(piece,move_king)and not self.in_check(left_rook, move_rook):
                                     left_rook.add_move(move_rook) #append new rook move
                                     piece.add_move(move_king)
                              else:
                                left_rook.add_move(move_rook)
                                piece.add_move(move_king)
                              



            # kingside castling
              right_rook=self.squares[row][7].piece
              if isinstance(right_rook , Rook):
                  if not right_rook.moved:
                      for column in range(5,7):
                          if self.squares[row][column].has_piece():
                              break #if there is a piece between king and queen rook we cant castle
                          if column==6:
                              piece.right_rook=right_rook
                              #rook moves
                              initial=Square(row,7)
                              final=Square(row,5)#rook moves 3
                              move_rook = Move(initial,final)
                              

                              #king move
                              initial=Square(row,col)
                              final=Square(row,6)#king moves 2
                              move_king = Move(initial,final)
                              if bool:
                                  if not self.in_check(piece,move_king)and not self.in_check(right_rook, move_rook):
                                     right_rook.add_move(move_rook) #append new rook move
                                     piece.add_move(move_king)
                              else:
                                right_rook.add_move(move_rook)
                                piece.add_move(move_king)
    
    

        


        

    
    

              
                 


            
            
                              
            


                      


        if isinstance(piece, Pawn):
            pawn_moves()
        elif isinstance(piece, Knight):
            knight_moves()
        elif isinstance(piece, Bishop):
            straight_line_moves(
                [
                    (-1,1),   #upright diagonal
                    (-1,-1),  #upleft diagonal
                    (1,1),    #downright diag
                    (1,-1)    #downleft
                ]
            )
        elif isinstance(piece, Rook):
            straight_line_moves(
                [
                    (-1,0),   #up
                    (0,1),    #right
                    (1,0),    #down
                    (0,-1)    #left
                ]
            )
        elif isinstance(piece, Queen):
            straight_line_moves(
                [
                    (-1,1),(-1,-1),(1,1),(1,-1),
                    (-1,0),(0,1),(1,0),(0,-1)
                ]
            )
        elif isinstance(piece, King):
            king_moves()

    def _create(self):
        for row in range(ROWS):
            for col in range(COLS):
                self.squares[row][col] = Square(row, col)

    def _add_pieces(self, color):
        row_pawn, row_other = (6,7) if color == 'white' else (1,0)

        #pawns 
        for col in range(COLS):
            self.squares[row_pawn][col] = Square(row_pawn, col, Pawn(color))

        #knights
        self.squares[row_other][1] = Square(row_other, 1, Knight(color))
        self.squares[row_other][6] = Square(row_other, 6, Knight(color))

        #bishops
        self.squares[row_other][2] = Square(row_other, 2, Bishop(color))
        self.squares[row_other][5] = Square(row_other, 5, Bishop(color))

        #Rooks
        self.squares[row_other][0] = Square(row_other, 0, Rook(color))
        self.squares[row_other][7] = Square(row_other, 7, Rook(color))

        #queen
        self.squares[row_other][3] = Square(row_other, 2, Queen(color))

        #King
        king = King(color)
        self.squares[row_other][4] = Square(row_other, 4, king)
        if color == 'white':
           self.white_king = king
        else:
           self.black_king = king
           self.black_king = king


