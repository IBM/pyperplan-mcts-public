"""
The simplest SEXP (S-expression, i.e., lisp notation) parser.
"""

import io
from dataclasses import dataclass

class ClosingParens(Exception):
    pass


@dataclass
class ObjectLimit:
    limit : float = 1e8
    current : int = 0


def read_char(f):
    """
    Read the next char.
    """
    return f.read(1)


def peek_char(f):
    """
    Read the next char without advancing the file descriptor.
    """
    pos = f.tell()
    c = f.read(1)
    f.seek(pos)
    return c


def read(f, limit=ObjectLimit()):
    if not isinstance(limit, ObjectLimit):
        limit = ObjectLimit(limit = limit)

    while (limit.current < limit.limit):
        c = peek_char(f)
        if c == "":             # EOF
            return None
        elif c in " \n":
            read_char(f)
        elif c in "(":
            limit.current += 1
            return read_parens(f,limit)
        elif c in ")":
            raise ClosingParens()
        elif c in ";":
            f.readline()
        else:
            limit.current += 1
            symbol = ""
            while True:
                c = peek_char(f)
                if c in " \n();":
                    break
                read_char(f)
                symbol += c
            return symbol


def read_parens(f, limit=ObjectLimit()):
    if not isinstance(limit, ObjectLimit):
        limit = ObjectLimit(limit = limit)

    read_char(f)                   # (
    objs = []
    while (limit.current < limit.limit):
        try:
            objs.append(read(f,limit))
        except ClosingParens:
            break
    read_char(f)                   # )
    return objs


def slurp(filename,limit=float("inf")):
    if not isinstance(limit, ObjectLimit):
        limit = ObjectLimit(limit = limit)
    with open(filename, "r") as f:
        return read(f,limit)


if __name__ == "__main__":
    import glob
    import random
    import tqdm
    import multiprocessing as mp
    testfiles = glob.glob("downward-benchmarks/*/*.pddl")
    random.shuffle(testfiles)
    testfiles = testfiles[:100]
    timeout = 10
    with mp.Pool() as p:
        # limit the objects
        lazy_results = []
        for f in testfiles:
            lazy_results.append(p.apply_async(slurp, (f,20)))
        for f,lr in tqdm.tqdm(zip(testfiles, lazy_results),total=len(testfiles)):
            try:
                result = lr.get(timeout=timeout)
            except mp.TimeoutError:
                print(f"failed to parse within {timeout} sec:", f)

        # without limits
        lazy_results = []
        for f in testfiles:
            lazy_results.append(p.apply_async(slurp, (f,)))
        for f,lr in tqdm.tqdm(zip(testfiles, lazy_results),total=len(testfiles)):
            try:
                result = lr.get(timeout=timeout)
            except mp.TimeoutError:
                print(f"failed to parse within {timeout} sec:", f)



