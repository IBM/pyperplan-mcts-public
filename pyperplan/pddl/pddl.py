#
# This file is part of pyperplan.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>
#

from __future__ import annotations # necessary for forward-referenced classes

"""
This module contains all data structures needed to represent a PDDL domain and
possibly a task definition.
"""

from typing import Optional, Union, Sequence

class Type:
    """
    This class represents a PDDL type.
    """

    def __init__(self, name: str, parent : Optional[Type]):
        self.name   = name.lower()
        self.parent = parent

    def __str__(self):
        return self.name


def _str_typed_variable(name:str, types:Optional[list[Type]]) -> str:
    if types is None:
        return name
    elif isinstance(types, Type):
        return f"{name} - {types}"
    else:
        if len(types) == 1:
            return f"{name} - {types[0]}"
        else:
            return f"{name} - (and {' '.join(map(str,types))})"


class Predicate:
    def __init__(self, name: str, signature: list[tuple[str , Optional[list[Type]]]]):
        """
        name: The name of the predicate.
        signature: A list of tuples (name, [types]) to represent a list of
                   parameters and their type(s).
        """
        self.name      = name
        self.signature = signature

    def __str__(self):
        return f"({self.name} {' '.join([_str_typed_variable(name,types) for name, types in self.signature])})"


# Formula is unused right now!
class __Formula:
   def __init__(self, operator, operands=[]):
       # right now we only need AND
       self._operator = operator # 'AND' | 'OR' | 'NOT'
       self._operands = operands

   def getOperator(self):
       return self._operator
   operator = property(getOperator)

   def getOperands(self):
       return self._operands
   operands = property(getOperands)


class Effect:
    def __init__(self):
        """
        addlist: Set of predicates that have to be true after the action
        dellist: Set of predicates that have to be false after the action
        """
        self.addlist : set[Predicate] = set()
        self.dellist : set[Predicate] = set()

    def __str__(self):
        pos = ' '.join([str(p) for p in self.addlist])
        neg = ' '.join(['(not '+str(p)+')' for p in self.dellist])
        return f"(and {pos} {neg})"


class Action:
    def __init__(self,
                 name         : str                                    ,
                 signature    : list[tuple[str , list[Type]]],
                 precondition : list[Predicate]                        ,
                 effect       : Effect                                 ):
        """
        name: The name identifying the action
        signature: A list of tuples (name, [types]) to represent a list of
                   parameters an their type(s).
        precondition: A list of predicates that have to be true before the
                      action can be applied
        effect: An effect instance specifying the postcondition of the action
        """
        self.name         = name
        self.signature    = signature
        self.precondition = precondition
        self.effect       = effect

    def __str__(self):
        return \
            f"\n  (:action {self.name}"+ \
            f"\n   :parameters    ({' '.join([_str_typed_variable(name,types) for name, types in self.signature])})" + \
            f"\n   :preconditions (and {' '.join(map(str,self.precondition))})" + \
            f"\n   :effects       {str(self.effect)}" + \
            ")"


class Domain:
    def __init__(self,
                 name         : str,
                 types        : dict[str, Type],
                 predicates   : dict[str, Predicate],
                 actions      : dict[str, Action],
                 constants    : dict[str, Type]):
        """
        name: The name of the domain
        types: A dict of typename->Type instances in the domain
        predicates: A list of predicates in the domain
        actions: A list of actions in the domain
        constants: A dict of name->type pairs of the constants in the domain
        """
        self.name       = name
        self.types      = types
        self.predicates = predicates
        self.actions    = actions
        self.constants  = constants

    def __str__(self):
        return \
            f"\n(define (domain {self.name})"+ \
            f"\n  (" +'\n    '.join([":types"]+[ _str_typed_variable(name, t.parent) for name, t in self.types.items()])+")" + \
            f"\n  (" +'\n    '.join([":predicates"]+[str(p) for p in self.predicates.values()])+")" + \
            f"\n  (" +'\n    '.join([":constants"] +[_str_typed_variable(name,types) for name, types in self.constants.items()])+ ")" + \
            ''.join([str(a) for a in self.actions.values()]) + \
            ")"


class Problem:
    def __init__(self,
                 name               : str            ,
                 domain             : Domain         ,
                 objects            : dict[str, Type],
                 init               : list[Predicate],
                 goal               : list[Predicate],):
        """
        name: The name of the problem
        domain: The domain in which the problem has to be solved
        objects: A dict name->type of objects that are used in the problem
        init: A list of predicates describing the initial state
        goal: A list of predicates describing the goal state
        """
        self.name                   = name
        self.domain                 = domain
        self.objects                = objects
        self.initial_state          = init
        self.goal                   = goal

    def __str__(self):
        return \
            f"\n(define (problem {self.name})"+ \
            f"\n  (:domain {self.domain.name})"+ \
            f"\n  (" +'\n    '.join([":objects"]+[_str_typed_variable(name,types) for name, types in self.objects.items()])+")" + \
            f"\n  (" +'\n    '.join([":init"]   +[str(p) for p in self.initial_state])+")" + \
            f"\n  (:goal (and {' '.join(map(str,self.goal))})))"
