class Move:
    def __init__(self,initial,final):
        self.initial =initial
        self.final=final
    
    
    
    def __eq__(self, other):
        return self.initial == other.initial and self.final== other.final   
    
    def __eq__(self, other):
        return isinstance(other, Move) and self.initial == other.initial and self.final == other.final

    def __hash__(self):
        return hash((self.initial.row, self.initial.col, self.final.row, self.final.col))