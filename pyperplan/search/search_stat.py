

import sys
from dataclasses import dataclass
from typing import Optional
from .searchspace import SearchNode

@dataclass
class SearchResult:
    expansions : int = sys.maxsize
    generations: int = sys.maxsize
    evaluations: int = sys.maxsize
    elapsed    : float = 1e32
    rss     : int = sys.maxsize
    goal_node : Optional[SearchNode] = None
    h_init : int = sys.maxsize
    h_hwm  : int = -sys.maxsize
    above_init : int = 0


@dataclass
class SearchLimit:
    min_expansions : int = sys.maxsize
    min_generations: int = sys.maxsize
    min_evaluations: int = sys.maxsize
    min_elapsed    : float = 1e32
    min_rss     : int = sys.maxsize
    max_expansions : int = sys.maxsize
    max_generations: int = sys.maxsize
    max_evaluations: int = sys.maxsize
    max_elapsed    : float = 1e32
    max_rss     : int = sys.maxsize
    def status(self, result : SearchResult):

        def p(minmax,key):
            strings = [
                (f"self.{minmax}_{key}").ljust(20),
                ("("+str(getattr(self,f"{minmax}_{key}"))+")").rjust(22),
                " <= ",
                (f"result.{key}").ljust(20),
                ("("+str(getattr(result,key))+")").rjust(22),
                (" : "+str(getattr(self,f"{minmax}_{key}")<=getattr(result,key))).ljust(10),
            ]
            print("".join(strings))
            pass

        p("max","expansions")
        p("max","generations")
        p("max","evaluations")
        p("max","elapsed")
        p("max","rss")
        above_max = (self.max_expansions  <= result.expansions  or \
                     self.max_generations <= result.generations or \
                     self.max_evaluations <= result.evaluations or \
                     self.max_elapsed     <= result.elapsed     or \
                     self.max_rss         <= result.rss)
        print(f"above max limit: {above_max}")

        p("min","expansions")
        p("min","generations")
        p("min","evaluations")
        p("min","elapsed")
        p("min","rss")
        above_min = (self.min_expansions  <= result.expansions  and \
                     self.min_generations <= result.generations and \
                     self.min_evaluations <= result.evaluations and \
                     self.min_elapsed     <= result.elapsed     and \
                     self.min_rss         <= result.rss)
        print(f"above min limit: {above_min}")
        print(f"above limit: {above_max or above_min}. self.satisfy returns {not (above_max or above_min)}")
        pass

    def satisfy(self, result : SearchResult):
        if self.max_expansions  <= result.expansions  or \
           self.max_generations <= result.generations or \
           self.max_evaluations <= result.evaluations or \
           self.max_elapsed     <= result.elapsed     or \
           self.max_rss         <= result.rss:
            return False
        if self.min_expansions  <= result.expansions  and \
           self.min_generations <= result.generations and \
           self.min_evaluations <= result.evaluations and \
           self.min_elapsed     <= result.elapsed     and \
           self.min_rss         <= result.rss:
            return False
        return True


