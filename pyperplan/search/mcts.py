#
# Monte-Carlo Tree Search
#

"""
Implements the Monte-Carlo Tree Search (mcts) algorithm with parameterized node evaluation (g/UCS, UCB, and THTS).

An algorithm variant is specified by the arguments passed to the `MCTS` class constructor.

NOTE on REPRODUCIBILITY:

    For reproducible runs, PYTHONHASHSEED must have already been exported with a known value before the PDDL was parsed and grounded, and a --seed with a known value must also have been passed to `planning_experiment.py` (i.e., rng passed to MCTS constructor must be seeded with known seed).

"""

from __future__ import annotations # necessary for forward-referenced classes

import heapq
import math
import operator
import scipy
import logging
import time
import os
import psutil
from functools import reduce
from abc import ABC, abstractmethod

import numpy as np

from .search_stat import SearchResult, SearchLimit
from .conjugate import (
    GaussianConjugate,
    GaussianMinConjugate,
    GaussianMinMeanConjugate,
    UniformConjugate,
    PowerConjugate,
    TruncatedGaussianConjugate,
    GeneralizedParetoConjugate,
    NonParametric,
)
from .state_packer import Packer

from ..task import Task, Facts, Operator
from typing import Optional


class UID:
    def __init__(self):
        self.id = 0

    def next(self):
        self.id += 1
        return self.id

uid = UID()

class MCTS:
    def __init__(self,
                 task                 : Task,
                 keep_dead_ends       : bool                          = False,
                 evaluator                                            = None,
                 rng                  : Optional[np.random.Generator] = None,
                 early_goal_detection : bool                          = True,
                 **kwargs):
        """
        @param task         return value of `planner._ground` (`task.Task`, I think)
        @param evaluator    initialized heuristic function specific to the specified `task` and to specific algorithm variant
        @param rng          seeded rng. If `evaluator` was passed an `rng` during its initialization, the same `rng` should be passed here. Note: this does not affect whether the hFF regular or hFFrand randomized heuristic is used, since that heuristic must be initialized in whichever preferred fashion and passed as `evaluator` to this MCTS constructor.
        """
        self.node_class.initialize(**kwargs) # set up the node class
        self.task : Task = task
        self.packer = Packer(task.facts)
        self.evaluator = evaluator
        self.rng : Optional[np.random.Generator] = rng
        self.tree : _MCTSNode = self.node_class(self.packer.pack(task.initial_state), None, None, self.packer)
        self.tree.evaluate(evaluator)
        self.evaluator = evaluator
        self.expansions = 0
        self.evaluations = 0
        self.generations = 0
        # Transposition Table for duplicate detection, and pruning new node vs. transposing old subtree per low g
        self.TT : dict[Facts, _MCTSNode]= dict()
        self.TT[self.packer.pack(task.initial_state)] = self.tree
        self._backup_tie_break_id = 0
        self.keep_dead_ends = keep_dead_ends
        self.early_goal_detection = early_goal_detection


    @property
    def node_class(self):
        return eval(self.__class__.__name__+"Node")


    def select_leaf(self, node):
        ## Shit! Python has a maximum recurison limit.
        #
        # if node.children:
        #     child = node.select_child(self.rng)
        #     g, leaf = self.select_leaf(child)
        #     return g+1, leaf
        # else:
        #     return 0, node

        g = 0
        while node.children:
            node = node.select_child(self.rng)
            g += 1
        return g, node


    def expand(self, g, leaf):
        backup_queue = []
        heapq.heappush(backup_queue, (-g, uid.next(), leaf))

        for action, child_state in self.task.get_successor_states(leaf.state):
            self.result.generations += 1
            packed_child_state = self.packer.pack(child_state)
            if packed_child_state in self.TT: # i.e., duplicate state
                existing_node = self.TT[packed_child_state]
                existing_node_g = existing_node.g()
                if g + 1 < existing_node_g: # new node is better
                    # detatch from the old parent
                    del existing_node.parent.children[existing_node.action]
                    # this could make the old parent a dead-end, which should be locked.
                    heapq.heappush(backup_queue, (-(existing_node_g - 1), uid.next(), existing_node.parent))

                    # attach to the new parent
                    existing_node.parent = leaf
                    existing_node.action = action
                    leaf.children[action] = existing_node
                else:
                    continue

            else: # Novel state; generate node
                child_node = self.make_child_node(leaf, action, packed_child_state)
                if self.early_goal_detection and self.task.goal_reached(child_state):
                    self.result.goal_node=child_node
                    return backup_queue

                is_dead_end = child_node.evaluate(self.evaluator)
                self.result.evaluations += 1

                if is_dead_end and not self.keep_dead_ends:
                    del child_node.parent.children[child_node.action]
                    del child_node
                    continue

                mean = child_node.h_predictive().mean()
                if isinstance(mean, np.ndarray): # NonParametricEvaluator for ThresholdAscentNode, ExtremeHunterNode, RobustUCTNode
                    # assert isinstance(child_node.h_predictive(), scipy.stats.multinomial)
                    values = np.arange(len(mean))
                    mean = np.dot(values, mean)

                h = int(mean)
                if h > self.result.h_init:
                    self.result.above_init += 1
                self.result.h_hwm = max(self.result.h_hwm, h)

                self.TT[packed_child_state] = child_node

        return backup_queue


    def backpropagate(self, backup_queue):
        lock_backup_queue = backup_queue.copy()
        while lock_backup_queue:
            (_, _, node) = heapq.heappop(lock_backup_queue)
            while True:
                node_is_locked_now = node.backup_lock_status()
                if node_is_locked_now and node.parent:
                    node = node.parent
                else:
                    break

        while backup_queue:
            # TODO convert to heap queue instead of sorting list
            (minusg, _, node) = heapq.heappop(backup_queue)
            g = - minusg
            node.backup()
            if node.parent:
                heapq.heappush(backup_queue, (-(g-1), uid.next(), node.parent))


    def search(self,limit=SearchLimit()):

        mean = self.tree.h_predictive().mean()
        if isinstance(mean, np.ndarray): # NonParametricEvaluator for ThresholdAscentNode, ExtremeHunterNode, RobustUCTNode
            # assert isinstance(self.tree.h_predictive(), scipy.stats.multinomial)
            values = np.arange(len(mean))
            mean = np.dot(values, mean)

        logging.debug(mean)
        h_init = int(mean)

        self.result = SearchResult(
            expansions  = 0,
            generations = 1, # already generated in self.__init__
            evaluations = 1, # already evaluated in self.__init__
            elapsed     = 0.0,
            h_init      = h_init,
            h_hwm       = h_init,
            above_init  = 0,
        )

        best_criteria = None

        time1 = time.process_time()
        rss1 = psutil.Process(os.getpid()).memory_info().rss
        def check_limit():
            self.result.rss = psutil.Process(os.getpid()).memory_info().rss
            self.result.elapsed = time.process_time() - time1
            return limit.satisfy(self.result)

        # Search until we find a solution
        while check_limit():
            # SELECT leaf (in-tree policy; action selection)
            if self.tree.locked:
                # just return failure instead of raising exception
                return self.result

            g, leaf = self.select_leaf(self.tree)

            if self.task.goal_reached(leaf.state):
                logging.info("Goal found!")
                self.result.goal_node=leaf
                return self.result

            if leaf.parent is not None:
                current_criteria = leaf.criteria()
                if best_criteria is None or current_criteria < best_criteria:
                    best_criteria = current_criteria
                    logging.info(f"best: {best_criteria} " +
                                 f"ex:{self.result.expansions} " +
                                 f"ev:{self.result.evaluations} " +
                                 f"gen:{self.result.generations} " +
                                 f"{self.result.elapsed:.2f}s " +
                                 f"{self.result.rss>>20}MiB " +
                                 f"{self.result.elapsed/self.result.evaluations:.2f}s/ev "
                                 f"{((self.result.rss-rss1)>>20)/self.result.elapsed:.1f}MiB/s")

            self.result.expansions += 1

            backup_queue = self.expand(g,leaf)

            if self.result.goal_node is not None:
                logging.info("Goal found! (early goal detection)")
                return self.result

            self.backpropagate(backup_queue)

        logging.info("Goal not found within the resource limit")
        return self.result


    def make_child_node(self, node, action, packed_child_state : bytes):
        child_node = self.node_class(packed_child_state, node, action, self.packer)
        node.children[action] = child_node
        return child_node




class _MCTSNode(ABC):
    @classmethod
    def initialize(cls, n0=1, var0=0.2, **kwargs):
        """Configure the class itself."""
        cls.n0 = n0
        cls.var0 = var0
        logging.info("initialized the node class! _MCTSNode")
        logging.warning(f"surplus unrecognized unused benign keywords for MCTS (ignored): {kwargs}")
        pass


    def evaluate_sub(self, evaluator):
        # if evaluator.rng exists, and if n0 > 1, then it will sample values n0 times
        if evaluator.rng is not None:
            hs = [ evaluator(self) for _ in range(self.n0) ]
            if isinstance(hs[0], tuple):
                # relaxed_plans = [ h[1] for h in hs ]
                preferred_ops = set() # set[str]
                for h in hs:
                    if h[1] is not None: # --- None if h[0] = inf
                        preferred_ops |= h[1]
                hs = [ h[0] for h in hs ]
                return hs, { opname for opname in preferred_ops }
            else:
                return hs, None
        else:
            h = evaluator(self)
            if isinstance(h, tuple):
                if h[1] is not None: # --- None if h[0] = inf
                    return [ h[0] ], { opname for opname in h[1] }
                else:
                    return [ h[0] ], None
            else:
                return [ h ], None


    def evaluate(self, evaluator):
        hs, self.preferred_ops = self.evaluate_sub(evaluator)

        self.h_raw = self.conjugate_class.from_samples(hs, self.var0)
        self.h = self.h_raw
        return self.dead_end()


    def __init__(self, packed_state:bytes, parent:_MCTSNode, action:Operator, packer:Packer):
        self.packer : Packer = packer
        self.packed_state : bytes = packed_state
        self.parent : _MCTSNode = parent
        self.action : Operator = action
        self.children : dict[Operator,_MCTSNode] = dict() # map from an action name to a node
        self.locked = False


    @property
    def state(self):
        return self.packer.unpack(self.packed_state)

    def __repr__(self):
        action_name = "root"
        if self.action:
            action_name = self.action.name
        if self.locked:
            locked_status = "*"
        else:
            locked_status = " "
        return f"<node #{id(self)}{locked_status}{action_name} {self.packed_state}>"


    def g(self):
        """
        Calculate this node's g value.
        """
        g_value = 0
        node = self
        while node.parent:
            g_value += 1
            node = node.parent
        return g_value


    def select_child(self, rng : np.random.Generator):
        """
        Select a child of a node according to the algorithm-specific procedure.
        """
        if self.preferred_ops is not None:
            # note: False < True.
            hs = [(child.action.name not in self.preferred_ops, child.criteria())
                  for child in self.unlocked_children]
        else:
            hs = [child.criteria() for child in self.unlocked_children]
        min_h = min(hs)
        if min_h != min_h:
            print(hs)
            print([child.h for child in self.unlocked_children])
            print([child.h.maximum_likelihood_predictive().mean() for child in self.unlocked_children])
            print([child.h.maximum_likelihood_predictive().a for child in self.unlocked_children])
            print([child.h.maximum_likelihood_predictive().b for child in self.unlocked_children])
            try:
                print([child.h.posterior_predictive_mean() for child in self.unlocked_children])
                print([child.h.posterior_predictive_upper_bound() for child in self.unlocked_children])
            except AttributeError:
                pass

            self.visualize_subtree()
            raise ValueError("the criteria is a NaN")
        return rng.choice([child for h, child in zip(hs,self.unlocked_children) if h == min_h])


    @property
    def unlocked_children(self):
        return list(filter(lambda n: n.locked is False, list(self.children.values())))


    def backup_lock_status(self):
        """
        If all of `node`'s children are locked, or if `node` has no children, then `node` is locked.
        """

        if all([ child.locked for child in self.children.values()]):
            self.locked = True
        else:
            self.locked = False

        return self.locked


    def visualize_subtree(self):
        print("\n--------TREE--------")
        def rec(node, depth):
            tab = "  " * depth * 2

            print(f"{node.h}".rjust(60)+ " " + tab + f"{node}")
            for child in node.children.values():
                rec(child, depth + 1)
        rec(self, 0)
        print("--------------------\n")


    def visualize_path(self):
        node = self
        path = list()
        path.append(node)
        while node.parent is not None:
            node = node.parent
            path.append(node)

        print("\n********PATH********")

        depth = 0
        while path:
            node = path.pop()
            tab = "  " * depth
            print(f"{depth} " + tab + f"{node}")
            depth += 1

        print("********************\n")


    # Copied from `pyperplan.search.searchspace.SearchNode`
    def extract_solution(self):
        """
        Returns the list of actions that were applied from the initial node to
        the goal node.
        """
        solution = []
        while self.parent is not None:
            solution.append(self.action)
            self = self.parent
        solution.reverse()
        return solution


    @abstractmethod
    def backup(self):
        """
        Calculates new statistics based on this node's children's statistics, and saves the new statistics to this node's corresponding fields.

        Note: in your implementation, make sure to handle case where backup is called on node whose value has previously been modified by backup, and, due to losing a child node to transposition, is again being backed up, but where transposition took the node's *last* child away, and so the heuristic must be called again to initialize the node. Or should we just store the original heuristic somewhere, so we don't have to pass than function around?
        """
        raise NotImplementedError


    def dead_end(self):
        """
        Return if the node is a dead-end based on heuristic value.
        Usually checks if the mean of the predictive distribution is infinite or nan,
        but it can be based on any statistic, e.g., min, median, or max.
        """
        mean = self.h_predictive().mean()
        return (mean == float("inf")) or (mean == -float("inf")) or (mean != mean)


    @abstractmethod
    def h_predictive(self):
        """
        Specify the predictive distribution.
        Usually implemented by a backup mixin, and
        returns either maximum_likelihood_predictive or posterior_predictive.
        """
        raise NotImplementedError



################################################################
# Backup classes: Propagate the statistics upward


class FrequentistBackup:
    def h_predictive(self):
        return self.h.maximum_likelihood_predictive()

    def backup(self):
        if self.children:
            # use the aggregate empirical distribution of the children
            # (note: this is merging multiple sets of samples,
            #  NOT simply adding the mean or anything! See __add__ methods in conjugate.py )
            self.h = reduce(operator.add, [child.h for child in self.children.values()])
        else:
            # use its own heuristic value
            self.h = self.h_raw


class BayesianBackup:
    def h_predictive(self):
        return self.h.posterior_predictive()

    def backup(self):
        if self.children:
            # perform the Bayesian posterior update, i.e.,
            # combine the prior distribution with the empirical distribution of the children
            self.h = reduce(operator.add, [child.h for child in self.children.values()], self.h_raw)
        else:
            # use the prior distribution
            self.h = self.h_raw



################################################################
# Evaluator classes: Generate a heuristic estimate == prior distribution for each node.


class GaussianEvaluator:
    conjugate_class = GaussianConjugate


class GaussianMinEvaluator:
    conjugate_class = GaussianMinConjugate


class GaussianMinMeanEvaluator:
    conjugate_class = GaussianMinMeanConjugate


class PeaksOverThresholdEvaluator:
    use_threshold = True

    def set_threshold(self,hs):
        # FIXED: 2023/06/04 ---- now we no longer prune values above the threshold because
        # it seems to cause errors. We only remove infinite values (dead-ends).

        # if self.use_threshold:
        #     if PeaksOverThresholdEvaluator.threshold is None:
        #         maxh = max(hs)
        #         print("initial state max h is",maxh)
        #         PeaksOverThresholdEvaluator.threshold = maxh + 1
        #
        #     hs = np.array(hs)
        #     return hs[hs < PeaksOverThresholdEvaluator.threshold] # ignore values above the threshold, as per Peaks-Over-Threshold EVT
        # else:
        #     return np.array(hs)

        hs = np.array(hs)
        return hs[np.isfinite(hs)]




class UniformEvaluator(PeaksOverThresholdEvaluator):
    conjugate_class = UniformConjugate

    def evaluate(self, evaluator):
        hs, self.preferred_ops = self.evaluate_sub(evaluator)

        data = self.set_threshold(hs)
        self.h_raw = self.conjugate_class.from_samples(data, self.var0)
        self.h = self.h_raw
        return self.dead_end()


class PowerEvaluator(PeaksOverThresholdEvaluator):
    """
    Power distribution is a reverted Generalized Pareto.
    Therefore, the reversion to model the minimum of the samples is already happening,
    and additional reversion is not necessary.
    The problem with this evaluator is that its support starts from 0, and is not adjusted by the minimum.
    We correct this with Generalized Pareto, whose parameter estimation is derived from Power.
    """
    conjugate_class = PowerConjugate

    def evaluate(self, evaluator):
        hs, self.preferred_ops = self.evaluate_sub(evaluator)

        data = self.set_threshold(hs)
        self.h_raw = self.conjugate_class.from_samples(data, self.var0)
        self.h = self.h_raw
        return self.dead_end()


class TruncatedGaussianEvaluator:
    conjugate_class = TruncatedGaussianConjugate


class GPEvaluator(PeaksOverThresholdEvaluator):
    """
    Generalized Pareto models the maximum, while we model the minimum of the samples.
    Therefore, we should reverse the samples.
    """

    conjugate_class = GeneralizedParetoConjugate

    def evaluate(self, evaluator):
        hs, self.preferred_ops = self.evaluate_sub(evaluator)

        data = self.set_threshold(hs)
        data = -data                          # invert data for maximization
        self.h_raw = self.conjugate_class.from_samples(data, self.var0)
        self.h = self.h_raw
        return self.dead_end()


class NonParametricEvaluator:
    conjugate_class = NonParametric


################################################################


class GBFSMinNode(FrequentistBackup, UniformEvaluator, _MCTSNode):
    def criteria(self):
        return self.h.maximum_likelihood_predictive().a         # use the lower bound of the uniform distribution


class GBFSMin(MCTS):
    pass


class GBFSMaxNode(FrequentistBackup, UniformEvaluator, _MCTSNode):
    def criteria(self):
        return self.h.maximum_likelihood_predictive().b         # use the upper bound of the uniform distribution


class _GBFSMax(MCTS):
    pass


class GBFSMeanNode(FrequentistBackup, GaussianEvaluator, _MCTSNode):
    def criteria(self):
        return self.h.maximum_likelihood_predictive().mean()        # use the average of the gaussian distribution


class GBFSMean(MCTS):
    pass




################################################################


class BaseUCTNode(_MCTSNode):
    @classmethod
    def initialize(cls, exploration_coefficient=None, **kwargs):
        super().initialize(**kwargs)
        if exploration_coefficient is None:
            exploration_coefficient = 1.0
        cls.exploration_coefficient = exploration_coefficient
        logging.info("initialized the node class! BaseUCTNode")


    def criteria(self):
        p = self.h_predictive()
        return p.mean() - self.exploration_coefficient * math.sqrt( 2 * math.log(self.parent.h.n) / self.h.n )



class UCTNode(GaussianEvaluator, FrequentistBackup, BaseUCTNode):
    pass


class UCT(MCTS):
    pass


class UCTStarNode(GaussianMinMeanEvaluator, FrequentistBackup, BaseUCTNode):
    pass


class UCTStar(MCTS):
    pass


class UCTPlusNode(GaussianMinEvaluator, FrequentistBackup, BaseUCTNode):
    pass


class UCTPlus(MCTS):
    pass


class BayesianUCTNode(GaussianEvaluator, BayesianBackup, BaseUCTNode):
    pass


class _BayesianUCT(MCTS):
    pass


class BayesianUCTStarNode(GaussianMinMeanEvaluator, BayesianBackup, BaseUCTNode):
    pass


class _BayesianUCTStar(MCTS):
    pass


class BayesianUCTPlusNode(GaussianMinEvaluator, BayesianBackup, BaseUCTNode):
    pass


class _BayesianUCTPlus(MCTS):
    pass



################################################################

class BaseUCTNormalNode(_MCTSNode):
    @classmethod
    def initialize(cls, **kwargs):
        super().initialize(**kwargs)
        logging.info("initialized the node class! BaseUCTNormalNode")


    def criteria(self):
        # "If there is a machine which has been played less than ceil(8 log n) times then play this machine"
        T = self.parent.h.n
        tj = self.h.n
        p = self.h_predictive()
        if len(self.parent.unlocked_children) > 1:
            minimum_trials = math.ceil(8*math.log(T))
            if any([c.h.n < minimum_trials for c in self.parent.unlocked_children]):
                if tj < minimum_trials:
                    return (0, p.mean())
                else:
                    return (1, p.mean())
            else:
                return (0, p.mean() - math.sqrt( 16 * math.log(T-1) * p.var() / (tj-1)))
        else:
            return (0, p.mean())



class UCTNormalNode(GaussianEvaluator, FrequentistBackup, BaseUCTNormalNode):
    pass


class UCTNormal(MCTS):
    pass


class UCTNormalStarNode(GaussianMinMeanEvaluator, FrequentistBackup, BaseUCTNormalNode):
    pass


class UCTNormalStar(MCTS):
    pass


class UCTNormalPlusNode(GaussianMinEvaluator, FrequentistBackup, BaseUCTNormalNode):
    pass


class UCTNormalPlus(MCTS):
    pass


class BayesianUCTNormalNode(GaussianEvaluator, BayesianBackup, BaseUCTNormalNode):
    pass


class _BayesianUCTNormal(MCTS):
    pass


class BayesianUCTNormalStarNode(GaussianMinMeanEvaluator, BayesianBackup, BaseUCTNormalNode):
    pass


class _BayesianUCTNormalStar(MCTS):
    pass


class BayesianUCTNormalPlusNode(GaussianMinEvaluator, BayesianBackup, BaseUCTNormalNode):
    pass


class _BayesianUCTNormalPlus(MCTS):
    pass



################################################################


class BaseUCTNormal2Node(_MCTSNode):
    @classmethod
    def initialize(cls, **kwargs):
        super().initialize(**kwargs)
        logging.info("initialized the node class! BaseUCTNode")


    def criteria(self):
        p = self.h_predictive()
        return p.mean() - math.sqrt( 2 * math.log(self.parent.h.n) * p.var() )



class UCTNormal2Node(GaussianEvaluator, FrequentistBackup, BaseUCTNormal2Node):
    pass


class UCTNormal2(MCTS):
    pass


class UCTNormal2StarNode(GaussianMinMeanEvaluator, FrequentistBackup, BaseUCTNormal2Node):
    pass


class UCTNormal2Star(MCTS):
    pass


class UCTNormal2PlusNode(GaussianMinEvaluator, FrequentistBackup, BaseUCTNormal2Node):
    pass


class UCTNormal2Plus(MCTS):
    pass


class BayesianUCTNormal2Node(GaussianEvaluator, BayesianBackup, BaseUCTNormal2Node):
    pass


class _BayesianUCTNormal2(MCTS):
    pass


class BayesianUCTNormal2StarNode(GaussianMinMeanEvaluator, BayesianBackup, BaseUCTNormal2Node):
    pass


class _BayesianUCTNormal2Star(MCTS):
    pass


class BayesianUCTNormal2PlusNode(GaussianMinEvaluator, BayesianBackup, BaseUCTNormal2Node):
    pass


class _BayesianUCTNormal2Plus(MCTS):
    pass



################################################################

# Cowan, Wesley, Junya Honda, and Michael N. Katehakis. "Normal bandits of
# unknown means and variances." The Journal of Machine Learning Research 18.1
# (2017): 5638-5665.

# UCB1-Normal is Uniform Fast Convergent, but not asymptotically optimal

class BaseCHKNormalNode(_MCTSNode):
    @classmethod
    def initialize(cls, **kwargs):
        super().initialize(**kwargs)
        logging.info("initialized the node class! BaseCHKNormalNode")


    def criteria(self):
        # "For n = 1,2,... 3N sample each bandit three times"
        T = self.parent.h.n
        tj = self.h.n
        p = self.h_predictive()
        if len(self.parent.unlocked_children) > 1:
            minimum_trials = 3
            if any([c.h.n < minimum_trials for c in self.parent.unlocked_children]):
                if tj < minimum_trials:
                    return (0, p.mean())
                else:
                    return (1, p.mean())
            else:
                return (0, p.mean() - math.sqrt( (T ** ( 2 / (tj - 2)) - 1 ) * p.var() ))
        else:
            return (0, p.mean())



class CHKNormalNode(GaussianEvaluator, FrequentistBackup, BaseCHKNormalNode):
    pass


class CHKNormal(MCTS):
    pass


class CHKNormalStarNode(GaussianMinMeanEvaluator, FrequentistBackup, BaseCHKNormalNode):
    pass


class CHKNormalStar(MCTS):
    pass


class CHKNormalPlusNode(GaussianMinEvaluator, FrequentistBackup, BaseCHKNormalNode):
    pass


class CHKNormalPlus(MCTS):
    pass



################################################################

# Cowan, Wesley, and Michael N. Katehakis. "An asymptotically optimal policy for
# uniform bandits of unknown support." arXiv preprint arXiv:1505.01918 (2015).

class CHKUniformNode(UniformEvaluator, FrequentistBackup, _MCTSNode):
    def criteria(self):
        # "For n = 1,2,... 3N sample each bandit three times"
        T = self.parent.h.n
        tj = self.h.n
        p = self.h_predictive()
        if len(self.parent.unlocked_children) > 1:
            minimum_trials = 3
            if any([c.h.n < minimum_trials for c in self.parent.unlocked_children]):
                if tj < minimum_trials:
                    return (0, p.mean())
                else:
                    return (1, p.mean())
            else:
                l, u = p.support()
                width = u - l       # upper bound - lower bound
                return (0, p.mean() - width * (T ** ( 1 / (tj - 2) ) - 1 ) / 2)
        else:
            return (0, p.mean())


class CHKUniform(MCTS):
    pass


class CHKPowerNode(PowerEvaluator, FrequentistBackup, _MCTSNode):
    def criteria(self):
        # "For n = 1,2,... 3N sample each bandit three times"
        T = self.parent.h.n
        tj = self.h.n
        p = self.h_predictive()
        if len(self.parent.unlocked_children) > 1:
            minimum_trials = 3
            if any([c.h.n < minimum_trials for c in self.parent.unlocked_children]):
                if tj < minimum_trials:
                    return (0, p.mean())
                else:
                    return (1, p.mean())
            else:
                l, u = p.support()
                width = u - l       # upper bound - lower bound
                return (0, p.mean() - width * (T ** ( 1 / (tj - 2) ) - 1 ) / 2)
        else:
            return (0, p.mean())


class CHKPower(MCTS):
    pass


################################################################

class UCTTunedNode(GaussianEvaluator, FrequentistBackup, _MCTSNode):
    @classmethod
    def initialize(cls, exploration_coefficient=None, **kwargs):
        super().initialize(**kwargs)
        if exploration_coefficient is None:
            exploration_coefficient = 1.0
        cls.exploration_coefficient = exploration_coefficient
        logging.info("initialized the node class! BaseUCTNode")


    def criteria(self):
        p = self.h_predictive()
        return p.mean() - self.exploration_coefficient * math.sqrt( math.log(self.parent.h.n) / self.h.n * min(0.25 , (p.var() + math.sqrt(2*math.log(self.parent.h.n) / self.h.n))))


class _UCTTuned(MCTS):
    """
    UCB-Tuned with Monte-Carlo (Frequentist) Backup.

    UCB-Tuned is an algorithm that appeared in the experimental section of Auer et al.
    that also uses a variance. This has no proven regret bound, but worked empirically better, and lead to UCB-V [TCS08].

    exploration_coefficient is set to 1.0 by default.
    """
    pass


class UCTVNode(TruncatedGaussianEvaluator, FrequentistBackup, _MCTSNode):
    @classmethod
    def initialize(cls, exploration_coefficient=None, **kwargs):
        super().initialize(**kwargs)
        if exploration_coefficient is None:
            exploration_coefficient = 1.0
        cls.exploration_coefficient = exploration_coefficient
        logging.info("initialized the node class! BaseUCTNode")


    def criteria(self):
        p = self.h_predictive()
        l, u = p.support()
        width = u - l       # upper bound - lower bound
        return p.mean() - math.sqrt( 2 * math.log(self.parent.h.n) * p.var() / self.h.n ) - self.exploration_coefficient * 3 * width * math.log(self.parent.h.n) / self.h.n


class UCTV(MCTS):
    """
    UCB-V with Monte-Carlo (Frequentist) Backup.

    exploration_coefficient is set to 1.0 by default.
    """
    pass





################################################################

class BaseNormalizedUCTNode(BaseUCTNode):
    """THTS version of the UCT, which normalizes the data into [0,1] with min/max"""

    @classmethod
    def initialize(cls, exploration_coefficient=None, **kwargs):
        super().initialize(**kwargs)
        logging.info("initialized the node class! BaseNormalizedUCTNode")
        if exploration_coefficient is None:
            logging.warn("BaseNormalizedUCTNode cannot use the variance, but exploration_coefficient=None. Using the default value of 1.0")
            exploration_coefficient = 1.0
        cls.exploration_coefficient = exploration_coefficient


    def select_child(self, rng : np.random.Generator):
        """
        Select a child of a node according to the algorithm-specific procedure.
        """

        def exploration(self):
            return self.exploration_coefficient * math.sqrt( 2 * math.log(self.parent.h.n) / self.h.n )

        exp_terms = np.array([exploration(child) for child in self.unlocked_children])
        means     = np.array([child.h_predictive().mean() for child in self.unlocked_children])
        min_mean, max_mean = means.min(), means.max()
        hs = means - exp_terms * (max_mean - min_mean)

        if self.preferred_ops is not None:
            # note: False < True.
            hs = [(child.action.name not in self.preferred_ops, h)
                  for child, h in zip(self.unlocked_children, hs)]

        min_h = min(hs)
        if min_h != min_h:
            self.visualize_subtree()
            raise ValueError("the criteria is a NaN")
        return rng.choice([child for h, child in zip(hs,self.unlocked_children) if h == min_h])



class NormalizedUCTNode(GaussianEvaluator, FrequentistBackup, BaseNormalizedUCTNode):
    pass


class NormalizedUCT(MCTS):
    """
    An ad-hoc THTS version of UCT which normalizes the costs to [0,1] using the maximum/minimum.
    """
    pass


class NormalizedUCTStarNode(GaussianMinMeanEvaluator, FrequentistBackup, BaseNormalizedUCTNode):
    pass


class NormalizedUCTStar(MCTS):
    """
    An ad-hoc THTS version of UCT* which normalizes the costs to [0,1] using the maximum/minimum.
    """
    pass


class NormalizedUCTPlusNode(GaussianMinEvaluator, FrequentistBackup, BaseNormalizedUCTNode):
    pass


class _NormalizedUCTPlus(MCTS):
    """
    An ad-hoc THTS version of UCT* which normalizes the costs to [0,1] using the maximum/minimum.
    """
    pass




################################################################


class BaseUCTUniformNode(_MCTSNode):
    def criteria(self):
        p : scipy.stats.rv_continuous = self.h_predictive()
        l, u = p.support()
        width = u - l       # upper bound - lower bound
        return p.mean() - width * math.sqrt( 6 * math.log(self.parent.h.n) * self.h.n )



class UCTUniformNode(FrequentistBackup, UniformEvaluator, BaseUCTUniformNode):
    pass


class UCTUniform(MCTS):
    pass


class BayesianUCTUniformNode(BayesianBackup, UniformEvaluator, BaseUCTUniformNode):
    pass


class _BayesianUCTUniform(MCTS):
    pass


################################################################


class BaseUCTPowerNode:
    def dead_end(self):
        ## these should be equivalent in Power distribution, so lets use the simplest / fastest solution
        # return self.h.maximum_likelihood_predictive().mean()
        # return self.h.maximum_likelihood_predictive().upper_bound()
        # return self.h.posterior_predictive_mean()
        # return self.h.posterior_predictive_upper_bound()
        # return self.h.u
        # XXXX Actually, there are two cases: self.h.u is -inf (or nan), and self.h.log_geo is -inf (or nan).
        u = self.h.u
        if (u == float("inf")) or (u == -float("inf")) or (u != u) :
            return True
        log_geo = self.h.log_geo
        if (log_geo == float("inf")) or (log_geo == -float("inf")) or (log_geo != log_geo) :
            return True
        return False



class UCTPowerNode(BaseUCTPowerNode, FrequentistBackup, PowerEvaluator, _MCTSNode):
    def criteria(self):
        p : scipy.stats.rv_continuous = self.h_predictive()
        l, u = p.support()
        width = u - l       # upper bound - lower bound
        # compute an upper confidence bound
        return p.mean() - width * math.sqrt( 6 * math.log(self.parent.h.n) * self.h.n )


class UCTPower(MCTS):
    pass


class BayesianUCTPowerNode(BaseUCTPowerNode, BayesianBackup, PowerEvaluator, _MCTSNode):
    """
    In Power, we don't have the corresponding rv_continuous class for the predictive distribution,
    therefore we must use a special method.
    """
    def criteria(self):
        width = self.h.posterior_predictive_upper_bound()
        # compute an upper confidence bound
        return self.h.posterior_predictive_mean() - width * math.sqrt( 2 * math.log(self.parent.h.n) * self.h.n )


class _BayesianUCTPower(MCTS):
    pass



################################################################

class UCTGPNode(FrequentistBackup, GPEvaluator, _MCTSNode):
    def dead_end(self):
        u = self.h.u
        if (u == float("inf")) or (u == -float("inf")) or (u != u) :
            return True
        l = self.h.l
        if (l == float("inf")) or (l == -float("inf")) or (l != l) :
            return True
        xi = self.h.xi # note: this part may signal a runtime warning (which is safe to ignore)
        if (xi == float("inf")) or (xi == -float("inf")) or (xi != xi) :
            return True
        return False

    def criteria(self):
        p : scipy.stats.rv_continuous = self.h_predictive()
        l, u = p.support()
        width = u - l       # upper bound - lower bound
        # compute an upper confidence bound, and revert it.
        return - ( p.mean() + width * math.sqrt( 2 * math.log(self.parent.h.n) * self.h.n ) )


class _UCTGP(MCTS):
    pass


################################################################

# Mixing UCTUniform and CHKUniform by using log T / tj \approx e^{ log T / tj } - 1 when log T / tj \approx 0

class UCTUniform2Node(UniformEvaluator, FrequentistBackup, _MCTSNode):
    def criteria(self):
        p : scipy.stats.rv_continuous = self.h_predictive()
        l, u = p.support()
        width = u - l       # upper bound - lower bound
        T = self.parent.h.n
        tj = self.h.n

        # return p.mean() - width * math.sqrt( 6 * math.log(T) * tj )
        # return p.mean() - width * math.sqrt( 6 * math.log(T) / tj * tj * tj )
        # return p.mean() - width * tj * math.sqrt( 6 * math.log(T) / tj )
        # return p.mean() - width * tj * math.sqrt( 3 * 2 * math.log(T) / tj )
        return p.mean() - width * tj * math.sqrt( 3 * (T ** ( 2 / tj ) - 1 ) )


class UCTUniform2(MCTS):
    pass


class UCTPower2Node(BaseUCTPowerNode, FrequentistBackup, PowerEvaluator, _MCTSNode):
    def criteria(self):
        p : scipy.stats.rv_continuous = self.h_predictive()
        l, u = p.support()
        width = u - l       # upper bound - lower bound
        T = self.parent.h.n
        tj = self.h.n

        # return p.mean() - width * math.sqrt( 6 * math.log(T) * tj )
        # return p.mean() - width * math.sqrt( 6 * math.log(T) / tj * tj * tj )
        # return p.mean() - width * tj * math.sqrt( 6 * math.log(T) / tj )
        # return p.mean() - width * tj * math.sqrt( 3 * 2 * math.log(T) / tj )
        return p.mean() - width * tj * math.sqrt( 3 * (T ** ( 2 / tj ) - 1 ) )


class UCTPower2(MCTS):
    pass


################################################################

# Max-k Bandits

class MaxSearchNode(FrequentistBackup, TruncatedGaussianEvaluator, _MCTSNode):
    """
    Implementation of MaxSearch, from
    Nobuaki Kikkawa, and Hiroshi Ohno. "Materials Discovery using Max K-Armed Bandit." arXiv preprint arXiv:2212.08225 (2022).
    """
    @classmethod
    def initialize(cls, exploration_coefficient=None, **kwargs):
        super().initialize(**kwargs)
        if exploration_coefficient is None:
            exploration_coefficient = 1 / math.sqrt(13.613) # according to page 12
        cls.exploration_coefficient = exploration_coefficient
        logging.info("initialized the node class! MaxSearchNode")

    def criteria(self):
        # Algorithm 2 in page 9.
        # we negate the rewards and the mean because Algorithm 2 is meant for maximization.

        nu = self.parent.h.n
        n = self.h.n
        rbest = - self.h.l        # negated

        if n == 0 or nu < 2:
            return (0, 0)           # ensure it is surely selected

        beta = self.exploration_coefficient * math.sqrt( math.log(nu) / n )
        gamma = - beta ** 2 + 2 * math.sqrt(2) * beta
        if gamma > math.log(2):
            return (0, 0)           # ensure it is surely selected

        m = - self.h.mu             # in paper, line 9, R/n. negated.
        s2 = self.h.sigma2 / (2 * (math.log(2) - gamma))
        z = math.sqrt(2 * math.pi * s2 ) * math.erfc((rbest - m) / math.sqrt(2 * s2))

        return (1, z)


class MaxSearch(MCTS):
    pass



class ThresholdAscentNode(FrequentistBackup, NonParametricEvaluator, _MCTSNode):
    """
    Implementation of ThresholdAscent, from
    Matthew J. Streeter, and Stephen F. Smith. "A simple distribution-free approach to the max k-armed bandit problem." International Conference on Principles and Practice of Constraint Programming. Berlin, Heidelberg: Springer Berlin Heidelberg, 2006.

    Δ in the paper is assumed to be 1, since our task is integer-cost.

    This algorithm first defines a tail distribution, i.e., the cutoff threshold from the hyperparameter s .
    Then it estimate the probability of exceeding the threshold for each arm.

    This is an ill-posed application, because ThresholdAscent assumes a fixed total budget n as a hyperparameter.
    """
    @classmethod
    def initialize(cls, threshold_sample=None, delta=None, horizon=None, **kwargs):
        super().initialize(**kwargs)
        if threshold_sample is None: # s in the paper
            threshold_sample = 100
        if delta is None:
            delta = 0.01
        if horizon is None:     # n in the paper
            horizon = 10000
        cls.threshold_sample = threshold_sample
        cls.delta = delta
        cls.horizon = horizon
        logging.info("initialized the node class! ThresholdAscentNode")

    def select_child(self, rng : np.random.Generator):
        # example:
        # 10 samples of h=1
        # 10 samples of h=4
        # 5 samples of h=5
        #
        # hist = self.h.hist                     # example: [0, 10,  0,  0, 10,  5]
        cum_hist = self.h.cumulative_histogram   # example: [0, 10, 10, 10, 20, 25]
        below = cum_hist < self.threshold_sample # example: [1,  1,  1,  1,  0,  0] with maximum_samples = 15
        threshold = np.count_nonzero(below)      # example: 4. ---- this is T in the paper

        self.T = threshold
        self.k = len(self.unlocked_children)
        return super().select_child(rng)

    def dead_end(self):
        return self.h.u == float("inf")

    def criteria(self):
        # Algorithm 2 in page 9.
        # we negate the rewards and the mean because Algorithm 2 is meant for maximization.

        T = self.parent.T       # example: T = 4.

        # example:
        # 3 samples of h=1
        # 5 samples of h=5
        #
        # cum_hist = self.h.cumulative_histogram  # example: [0, 3, 3, 3, 3, 8]
        cdf = self.h.cdf                          # example: [0, 0.375, 0.375, 0.375, 0.375, 1]
        if T < len(cdf):
            mu0 = cdf[T]                              # probability of exceeding the threshold.
        else:
            mu0 = 1
        n0  = self.h.n
        alpha = math.log(2 * self.horizon * self.parent.k / self.delta)

        U = mu0 - (alpha + math.sqrt(2 * n0 * mu0 * alpha + alpha**2))/n0 # note : using LCB.

        return U


class ThresholdAscent(MCTS):
    pass



from scipy.special import gamma

class ExtremeHunterNode(FrequentistBackup, NonParametricEvaluator, _MCTSNode):
    """
    Work-in-progress Implementation of ExtremeHunter. (Abandoned now)

    [1] Carpentier, Alexandra, and Michal Valko. "Extreme bandits." Advances in Neural Information Processing Systems 27 (2014).

    Its implementation relies on the estimator description in [2], but [1] does not describe the detail.

    [2] Carpentier, Alexandra, and Arlene KH Kim. "Adaptive and minimax optimal estimation of the tail coefficient." Statistica Sinica (2015): 1133-1144.

    This followup paper provides a shorter overall description, but it does not explain [2].

    [3] Achab, Mastane, et al. "Max k-armed bandit: On the extremehunter algorithm and beyond." Machine Learning and Knowledge Discovery in Databases: European Conference, ECML PKDD 2017, Skopje, Macedonia, September 18–22, 2017, Proceedings, Part II 17. Springer International Publishing, 2017.
    """
    @classmethod
    def initialize(cls, horizon=None, b=None, **kwargs):
        super().initialize(**kwargs)
        if horizon is None:     # n in the paper
            horizon = 10000
        cls.horizon = horizon
        if b is None:     # n in the paper
            b = 1.0
        cls.b = b
        logging.info("initialized the node class! ExtremeHunterNode")

    def select_child(self, rng : np.random.Generator):
        self.k = len(self.unlocked_children)
        self.delta = math.exp(- (math.log(self.n))**2)/(2*self.n*self.k)
        return super().select_child(rng)


    def criteria(self):
        # Page 7.
        # we negate the rewards and the mean because Algorithm 2 is meant for maximization.

        T = self.h.n
        n = self.parent.h.n
        u = self.h.u
        cdf = self.h.cdf
        b = self.b
        cum_hist = self.h.cumulative_histogram


        # estimating alpha and C for pareto distributions.
        # find the best k with Lepski's method.
        # Lepski's method is a method for choosing a "best" estimator (in an
        # appropriate sense) among a family of those, under suitable restrictions on this family.

        def p(k):
            ek = math.exp(k)
            if len(cdf) > ek:
                return cdf[ek]
            else:
                return 1.0

        def alpha(k):
            return math.log(p(k)) - math.log(p(k+1))

        def best_k():
            kmax = math.floor(math.log(u))
            threshold = (24 * math.log(2/self.delta)) / T

            A_delta = "fuck this is so undefined"

            for k1 in range(kmax):
                if p(k1+1) <= threshold:
                    continue

                for k2 in range(k1+1, kmax):
                    if p(k2+1) <= threshold:
                        continue

                    if abs(alpha(k1) - alpha(k2)) > A_delta / math.sqrt(T * p(k2+1)):
                        continue
                return k1

        def C(h):               # equasion (3)
            threshold = T ** (h/(2*b+1))
            if len(cum_hist) > threshold:
                count = cum_hist[threshold]
            else:
                count = 0
            return T**(1/(2*b+1)) * (1/T) * count

        h = 1 / alpha(k)

        # equasion (2)
        D = 1
        b1 = D * math.sqrt(- math.log(self.delta)) * T**(-b/(2*b+1))
        # equasion (3)
        threshold = T ** (h/(2*b+1))
        if len(cdf) > threshold:
            c = T**(1/(2*b+1)) * cdf[threshold]
        else:
            c = T**(1/(2*b+1))
        # equasion (4)
        E = 1
        b2 = E * math.sqrt(math.log(T/self.delta)) * math.log(T) * (T)**(-b/(2*b+1))
        # equasion (5)
        return ( (C(h) + b2) * n ) ** (h + b1) * gamma( 1 - h - b1 )


class ExtremeHunter(MCTS):
    pass



class RobustUCTNode(FrequentistBackup, NonParametricEvaluator, _MCTSNode):
    """
    Implementation of Robust UCB [2], which is shown to outperform and generalize ExtremeHunter/ExtremeETC [1].

    Just like MaxSearch paper did, I just used the standard empirical mean.

    We tried to implement truncated empirical mean and median-of-means, but we stopped.
    We stopped implemneting the truncated empirical mean that was evaluated in Achab et al.
    because it not only requires the reward information but also
    the history information (i.e., when/in which trial the reward was obtained),
    making it difficult to implement efficiently within MCTS framework.

    The median-of-means method [2,3] proposed as the mean-estimator is also difficult
    because the paper is super vague about how many blocks k to divide the dataset.
    I don't think the author ever try to implement it, since there is no empirical evaluation.

    Achab, Mastane, et al. "Max k-armed bandit: On the extremehunter algorithm and beyond." Machine Learning and Knowledge Discovery in Databases: European Conference, ECML PKDD 2017, Skopje, Macedonia, September 18–22, 2017, Proceedings, Part II 17. Springer International Publishing, 2017.
    Bubeck, S., Cesa-Bianchi, N., and Lugosi, G. (2013). Bandits with heavy tail. IEEE Transactions on Information Theory, 59(11):7711–7717.
    Alon, Noga, Yossi Matias, and Mario Szegedy. "The space complexity of approximating the frequency moments." Proceedings of the twenty-eighth annual ACM symposium on Theory of computing. 1996.
    """
    @classmethod
    def initialize(cls, epsilon=None, **kwargs):
        super().initialize(**kwargs)
        if epsilon is None:
            epsilon = 0.4
        cls.epsilon = epsilon
        logging.info("initialized the node class! MaxSearchNode")

    def dead_end(self):
        return self.h.u == float("inf")

    def select_child(self, rng : np.random.Generator):

        self.v = max([ c.h.moment(1+self.epsilon) for c in self.unlocked_children ])

        return super().select_child(rng)


    def criteria(self):
        # Algorithm 2 in page 9.
        # we negate the rewards and the mean because Algorithm 2 is meant for maximization.

        # tried to implement truncated mean; not possible in MCTS.
        #
        # v = self.parent.v
        # threshold = ((v * self.h.n) / 2 * math.log(self.parent.h.n)) ** (1/(1+e))
        #                   ^^^^^^^^ wrong!
        #
        # return mu - 4 * s2 ** (1/(1+e)) * ( 2 * math.log(self.parent.h.n) / self.h.n) ** (e/(1+e))

        # in bubek's paper,
        #
        # floor[ 8 log [e^(1/8) / delta] ]
        # floor[ 8 [log e^(1/8) - log delta] ]
        # floor[ [8 log e^(1/8) - 8 log delta] ]
        # floor[ [log e^(1/8)^8 - 8 log delta] ]
        # floor[ [log e - 8 log delta] ]
        # floor[ [ 1 - 8 log delta ] ]

        # In orignal paper by Alon, s2 = 2 log (1/epsilon)
        # thus the interpretation of this formula (which they don't fucking describe) is
        #
        # k = floor [ 1 + 2 log 1 / delta^4 ], where epsilon = delta^4
        #
        # I think the interpretation of the first 1 is to ensure that k is larger than > 1.
        #
        # and note, delta = t^-2, thus
        #
        # [ 1 - 8 log t^-2 ]
        # [ 1 + 16 log t ]
        #
        # k = math.floor(1 + 16 * math.log(self.parent.h.n))

        mu = self.h.moment(1)
        e = self.epsilon
        v = self.parent.v
        return mu - 4 * v ** (1/(1+e)) * ( 2 * math.log(self.parent.h.n) / self.h.n) ** (e/(1+e))


class RobustUCT(MCTS):
    pass



################################################################

class BaseTTTTNode(_MCTSNode):
    @classmethod
    def initialize(cls, alpha=None, **kwargs):
        super().initialize(**kwargs)
        cls.alpha = alpha
        logging.info("initialized the node class! BaseTTTTNode")

    def criteria(self):
        # TTTS does not use criteria, this is only by .search() for tracking search progress
        return self.h.maximum_likelihood_predictive().mean()        # use the average of the distribution

    def select_child(self, rng : np.random.Generator):
        """
        Select a child of a node by Two-Top Thompson Sampling.
        """
        # 1. sample each child's distribution
        # --> want list of tuples (sampled_value, child_node)
        samples = [
            (child.h.sample(rng), uid.next(), child)
            for child in self.unlocked_children
        ]
        # 2. argmin of the samples
        samples.sort(reverse=True)
        top_arm = samples.pop()[2]
        # 3. with probability alpha, return result from (2);
        if scipy.stats.bernoulli(self.alpha).rvs(random_state=rng)==1:
            return top_arm
        elif len(samples) == 0:
            # if there is only one arm, also return the top arm
            return top_arm
        else:
            # 4. otherwise, resample each child's distribution
            remaining_children = [this_sample[2] for this_sample in samples]
            samples = [
                (child.h.sample(rng), uid.next(), child)
                for child in remaining_children
            ]
            # 5. argmin of this second set of samples
            next_arm = min(samples)[2]
            return next_arm


class TTTTNormalNode(GaussianEvaluator, FrequentistBackup, BaseTTTTNode):
    pass


class TTTTNormal(MCTS):
    pass


class TTTTNormalStarNode(GaussianMinMeanEvaluator, FrequentistBackup, BaseTTTTNode):
    pass


class TTTTNormalStar(MCTS):
    pass


class TTTTNormalPlusNode(GaussianMinEvaluator, FrequentistBackup, BaseTTTTNode):
    pass


class TTTTNormalPlus(MCTS):
    pass


