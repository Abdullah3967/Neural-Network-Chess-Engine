class Move:
    def __init__(self,initial,final,promotion=None):
        self.initial =initial
        self.final=final
        self.promotion = promotion
    
    
    
    def __eq__(self, other):
        return (
            isinstance(other, Move)
            and self.initial == other.initial
            and self.final == other.final
            and self.promotion == other.promotion
        )

    def __hash__(self):
        return hash((
            self.initial.row,
            self.initial.col,
            self.final.row,
            self.final.col,
            self.promotion,
        ))
