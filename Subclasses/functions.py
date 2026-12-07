"""
This file contains the fundalmental functions for hypervectors.
That is, binding, unbinding, normalzing, and similarity.
"""

import numpy as np

DTYPE = np.complex64
class Function:
    """Functions are bind, unbind, sim, and phase normalize"""
    def bind (self, a,b):
        return (a*b)

    def unbind (self, s,b):
        return (s*b.conj()) # s/b = a + noise

    def phase_normalize(self, v, tiny = 1e-6):
        mag = np.abs(v)
        # if mag > tiny, divide by mag, else divide by 1
        return v / np.where(mag > tiny, mag,1)   # keep phase, set each entry's magnitude to 1

    def sim(self, a, b):
        """Return similarity of two vectors 'a' and 'b' """
        return np.real(np.vdot(a, b)) / len(a)
        #len(a) is the number of entries in the array 'a'
        