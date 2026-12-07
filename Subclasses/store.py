"""
---Store.py---
"""
import numpy as np
import json
import time
from datetime import datetime
from functions import Function
from statistics import NormalDist
DTYPE = np.complex64
func = Function()
ok = 0
class Store:

    def __init__(self, rng,dim):
        # TODO Input defintion of each kind of state here
        # ...
        # ...
        self.rng = rng
        self.dim = dim
        self.version = 5

        self.vec_counter = 0
        self.buffer_counter = 0 # for preoallocate
        self.buf = np.empty((10, self.dim), dtype=DTYPE)
        # TODO (Save and load) make state automatically update conditons => causes errors when not updated in Mars Memory.
        self.recipes = {}
        self.counts = {}
        self.types = {}           
        self.names = {}
        self.raw = {}
        self.ids = []
        self.rows ={}
        self.used_by = {}
        self.current = {} # current time of vector last accessed
        self.created = {} # time vector was created
        self.context = {} # store the predicitons

# -------------------------------------------------------
    def check(self, name, condition, detail =""):
        global ok
        if condition:
            print(f"PASS: {name}")
            ok += 1
        else:
            print(f"FAIL {name} {detail}")
    def check_all(self):
        self.check("ids == types", (len(self.ids) == self.buffer_counter), "vids are not equivalent to the buffer")
        self.check("IDS equivalent to rows", all(self.ids[self.rows[vid]] == vid for vid in self.rows), "ids and rows disagre")
    
# -------------------------------------------
    
    def get_recipe(self, vid):
        """Get the recipe of a particular vid"""
        return self.recipes[vid]
    
    def set_recipe(self, vid, new_recipe, new_type=None):
        self.recipes[vid] = new_recipe
        if new_type is not None:
            self.types[vid] = new_type
        self._invalidate(vid)
        
    def set_name(self,vid, new_name):
        """Set a name of a vid"""
        old_name = self.names[vid]
        self.names[vid] = new_name
        print(f"Name VID{vid} changed to {new_name}. Previously {old_name}")
    
    def get_time(self,vid):
            """Get the times of a vid. Returns last_accessed, created"""
            return self.current[vid], self.created[vid]
        
    def set_time(self,vid):
        """used for refreshing the last accessed time of a vector"""
        self.current[vid] = time.time() 
        
    def _invalidate(self,vid):
        """Drop vid's cached row and every row built from it"""
        # TODO Review this code in cleanup
        stale, seen = [vid], set() # what is seen and set()
        while stale: # i dont understand while [vid]
            v = stale.pop() # not sure what pop is doing in this instance, what is v? The vid?
            if v in seen: # i do not not what this is checking or what seen is
                continue # What is continue doing?
            seen.add(v) # what are we adding now?
            stale.extend(self.used_by.get(v, ())) #why are we extending stale??
        drop = {}
        for v in seen:                      # pass 1: drop all stale rows
            if v in self.rows:
                drop[v] = self.rows.pop(v)
        for v, row in drop.items():         # pass 2: now rebuild
            self.buf[row] = self.vector(v)
            self.rows[v] = row

    def delete_vector(self, vid):
        """Delete a vector from memory"""
        # Important for forgetting
        assert vid in self.types, f"no such vid: {vid}"
        # Need to check if it has a recipe, name.
        if vid in self.recipes:
            del self.recipes[vid]
        if vid in self.names[vid]:
            del self.names[vid] 
        del self.types[vid]   
        del self.ids[vid]   
        del self.current[vid]   
        del self.created[vid]   
        print(f"VID{vid} has been removed from memory.")

    def name(self, vid, name):
            """Assign a name to a vector"""
            self.names[vid] = name
        
    def get_name(self, input, vid = True):
        """Get the name of a vector"""
        if vid:
            # vid = True, input is a vid, return name
            return self.names[input] if input in self.names else None
        else:
            # vid = False, input is a name, return vid
            for k, v in self.names.items():
                if v == input:
                    return k
    # ---------------------------------------------------------------------------
    #      Atoms, Structures, Vector Build, Codebook, Buffer, Search()
    # ---------------------------------------------------------------------------
    def atom(self, atom_id):
        """Return vector atom with given id"""
        return np.exp(1j* np.random.default_rng(atom_id).uniform(0,2*np.pi, self.dim)).astype(DTYPE)

    def new_atom(self, name = None):
        """New Atom: Returns, vid, vector"""
        vid = self.vec_counter # Assign ID number to structure
        self.types[vid] = "ATOM" # assign the type of recipe with its ID
        self.created[vid] = time.time() # time created
        self.current[vid] = time.time() # set initial current time accessed
        vector = self.atom(vid) # create vector with vid
        self.add(vid,vector) # add vector to buffer
        self.vec_counter = self.vec_counter + 1 # increase counter for future IDs
        if name is not None:
                self.name(vid, name)
        return vid, vector
    
    def new_structure(self, recipe, kind, name = None):
        """Input recipe, type. Returns vid"""
        TYPES = {"SUM", "BOUND", "PAIR"}      # module level, next to DTYPE
        assert kind in TYPES, f"unknown kind {kind}" # !r adds quotes to it => "kind"

        vid = self.vec_counter # assign ID number to structure
        self.types[vid] = kind # assign the kind of recipe with its ID
        self.created[vid] = time.time() # time created
        self.current[vid] = time.time() # set initial current time accessed
        self.recipes[vid] = recipe # store the recipe
        # NOTE Not sure what exactly this for loop is doing, may need catching up on
        for part in recipe:
            for q in (part if isinstance(part, list) else [part]):
                self.used_by.setdefault(q, set()).add(vid)
        vector = self.vector(vid)
        self.add(vid,vector)
        self.vec_counter = self.vec_counter + 1 # increase counter for future IDs
        if name is not None:
            self.name(vid, name)

        return vid, vector
    
    def vector(self, vid):
        """Materialize vectors. Given an ID, build its vector
        Types: ATOM, PAIR, BOUND, SUM
        """
        assert vid in self.types, f"no such vid: {vid}" # catch if insert a vid that doesn't exist
        
        if vid in self.rows: # if vid is in self.rows
            return self.buf[self.rows[vid]]
        kind = self.types[vid]

        if kind == "ATOM":
            return self.atom(vid)
        else:
            recipe = self.recipes[vid]
        
        if kind == "PAIR":
            # a bind b + c bind d + ...
            # [[a,b],[c,d],...]
            acc = np.zeros(self.dim, DTYPE)
            for a_id, b_id in recipe:
                acc = acc + func.bind(self.vector(a_id), self.vector(b_id))
            return func.phase_normalize(acc)
            
        if kind == "BOUND":
            # a bind b binc c bind ...
            # [a,b,c,..]
            acc = np.ones(self.dim, DTYPE)
            for a_id in recipe:
                acc = acc * self.vector(a_id)
            return acc
        
        if kind == "SUM":
            # a + b + c + ..., [a,b,c,...]
            acc = np.zeros(self.dim, DTYPE)
            for a_id in recipe:
                acc = acc + self.vector(a_id)
            return func.phase_normalize(acc)
  
    def create_codebook(self, n):
        """Returns one codebook of n vectors"""
        phases = self.rng.uniform(0, 2*np.pi, size=(n, self.dim))
        C = np.exp(1j * phases).astype(DTYPE)               # shape (M, D)
        return C
    
    def add(self,vid, vector = None):
        """Create buffer that allocates memory as it grows"""
        if self.buffer_counter == self.buf.shape[0]:
            new_buf = np.empty((self.buf.shape[0]*2, self.dim), dtype=DTYPE)
            new_buf[:self.buffer_counter] = self.buf[:self.buffer_counter]
            self.buf = new_buf

        self.buf[self.buffer_counter] = self.vector(vid) if vector is None else vector
        self.ids.append(vid)
        self.rows[vid] = self.buffer_counter  
        self.buffer_counter = self.buffer_counter + 1
        

    def search(self, cue, window=.2, alpha=.01):
        """Find stored vectors similar to cue.
        Returns [(vid, sim), ...] with similarity decreasing.
        An empty list means nothing in the store is above chance.
        """
        assert isinstance(cue, np.ndarray) and cue.shape == (self.dim,), \
        f"cue must be a ({self.dim},) array, got {type(cue).__name__} {getattr(cue,'shape','')}"
        assert not np.isnan(cue).any(), "cue contains NaN"
        assert abs(np.abs(cue).mean() - 1) < 0.01, "cue is not unit-magnitude - normalize it first"

        M = self.buffer_counter # number of vectors to search - aka search space
        if M == 0:
            return []

        # 1.S score every stored vector against the cue, in one product
        scores = np.real(self.buf[:M] @ cue.conj()) / self.dim

        # 2. the floor: how high a score chance alone would produce
        floor = NormalDist().inv_cdf(1 - alpha/M) / np.sqrt(2*self.dim)

        # 3. throw away everything at or below chance
        valid = np.where(scores > floor)[0]
        if valid.size == 0:
            return []

        # 4. sort the survivors, highest first
        valid = valid[np.argsort(-scores[valid])]

        # 5. keep only what's close to the best
        best = scores[valid[0]]
        keep = valid[scores[valid] >= best * (1 - window)]

        # 6. buffer rows -> vids
        return [(self.ids[r], float(scores[r])) for r in keep]
    # -------------------------------------
    #       Savings, Loading, and reseting of Memory
    #
    #       TODO: Make state automatically update when new dicts/lists are createda
    # -------------------------------------
    def save(self, basename):
        """Save state to disk"""
        raw_ids = sorted(self.raw)
        state = {
            "version": self.version,
            "dim": int(self.dim),
            "ids": [int(i) for i in self.ids],
            "names": {int(k): v for k, v in self.names.items()},
            "recipes": {int(k): v for k, v in self.recipes.items()},
            "types": {int(k): v for k, v in self.types.items()},
            "raw_ids": [int(i) for i in raw_ids],
            "counter": int(self.vec_counter),
            "created": {int(k): v for k, v in self.created.items()},
            "current": {int(k): v for k, v in self.current.items()},
            "context": {k: [[int(v), int(n)] for v, n in d.items()] for k, d in self.context.items()},
            "counts": [[int(v), int(n)] for v, n in self.counts.items()],
            
             
        }
        with open(basename + ".json", "w") as f:
            json.dump(state, f, indent=2)

        arr = (np.stack([self.raw[i] for i in raw_ids]) if raw_ids
           else np.empty((0, self.dim), DTYPE))     # np.stack fails on an empty list
        np.save(basename + ".npy", arr)
    
    def load(self, basename):
        """Load state from disk"""
        with open(basename + ".json") as f:
            state = json.load(f)
        required = {"version", "dim", "counter","recipes","types", "created", "current","names","raw_ids", "ids", }
        missing = required - state.keys()
        if state["version"] != self.version:
            raise ValueError(f"format v{state['version']}, expected v{self.version}") # check if version is correct
        if state["dim"] != self.dim:
            raise ValueError(f"saved dim {state['dim']} != {self.dim}") # check if dimesnions are correct
        
        if missing:
            raise ValueError(f"{basename}.json is missing {missing} — stale format?")
        self.vec_counter = state["counter"]
        saved_ids = [int(i) for i in state["ids"]]
        self.recipes = {int(k): v for k, v in state["recipes"].items()}
        self.used_by = {}
        for vid, recipe in self.recipes.items():
            for part in recipe:
                for q in (part if isinstance(part, list) else [part]):
                    self.used_by.setdefault(q, set()).add(vid)
        self.names   = {int(k): v for k, v in state["names"].items()}
        self.types   = {int(k): v for k, v in state["types"].items()}
        self.created   = {int(k): v for k, v in state["created"].items()}
        self.current   = {int(k): v for k, v in state["current"].items()}
        self.context = {k: {int(v): int(n) for v, n in pairs} for k, pairs in state.get("context", {}).items()}
        self.counts = {int(v): int(n) for v, n in state.get("counts", [])}
        self.rows   = {}
        
        

        raw_ids = state["raw_ids"]
        arr = np.load(basename + ".npy")
        if len(raw_ids) != arr.shape[0]:
            raise ValueError(f"raw_ids {len(raw_ids)} != npy rows {arr.shape[0]}")
        self.raw = {int(i): arr[r] for r, i in enumerate(raw_ids)}

        self.ids = []
        self.buffer_counter = 0
        self.buf = np.empty((10, self.dim), dtype=DTYPE)
        for vid in saved_ids:
            self.add(vid)
    def backup(self, basename):
        self.save(f"{basename}_backup_{datetime.now():%Y%m%d_%H%M%S}")    
    def reset_memory(self,basename, confirm = False, backup = False):
        if (basename == "mars"):
            """Ensures that resetting Mars' memory requires a prompt"""
            confirm = True

        if confirm:
            try:
                ans = input(
                    f"This erases all {self.vec_counter} vectors and overwrites "
                    f"'{basename}' on disk. Type '{basename}' to confirm: "
                )
            except EOFError:  # no stdin (script, notebook, cron)
                print("No interactive input; reset aborted.")
                return False
            if ans.strip() != basename:
                print("Reset cancelled.")
                return False

        if backup:
            self._backup(basename)

        # Reset standard values
        self.vec_counter = 0
        self.buffer_counter = 0 # for preoallocate
        self.buf = np.empty((10, self.dim), dtype=DTYPE)

        self.recipes = {}
        self.types = {}           
        self.names = {}
        self.raw = {}
        self.ids = []
        self.rows = {}
        self.used_by = {}
        self.created = {}
        self.current = {}
        self.context = {}
        self.counts = {}
        
        self.save(basename)

