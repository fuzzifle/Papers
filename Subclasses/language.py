from store import Store
from functions import Function

import numpy as np
import math
seed = 0
dim = 2048 # vector dimesnion
rng = np.random.default_rng(seed)

func = Function()
class Language:
    def __init__(self, sto):
        self.sto = sto
    def transduce(self, text):
        """Convert text to vid array"""
        out = []
        for ch in text:
            vid = self.sto.get_name(ch, False)
            if vid is None:
                vid = self.sto.new_atom(str(ch))[0]
            out.append(vid) 
        return out

    def convert_to_text(self, array):
        """Takes vid array, and converts it back to string"""
        out = ""
        for id in array:
            out = out + (self.sto.get_name(int(id)))
        return out

    def position(self, n):
        """Position n = P bound with itself n times. Made once, then reused."""
        
        name = f"POS_{n}"
        vid = self.sto.get_name(name, False)
        if vid is None:                        # first time we need this position
            P = self.sto.get_name("P", False)
            if P is None:
                P = self.sto.new_atom("P")[0]
            vid = self.sto.new_structure([P] * n, "BOUND", name)[0]
        return vid

    def store_text(self, text):
        """Store text as sum of position(n) bind letter_n. Returns vid, vector, length."""
        vids = self.transduce(text)
        recipe = [[self.position(n + 1), v] for n, v in enumerate(vids)]
        vid, vector = self.sto.new_structure(recipe, "PAIR", text)
        return vid, vector, len(vids)


