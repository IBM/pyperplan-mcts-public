import re
import os
import sys
import glob
import argparse
import logging
import signal

from typing import Optional,Union

from sexp import slurp          # see sexp.py

import sys
sys.setrecursionlimit(1000000000)

TIMESTAMP_FORMAT = "%Y-%m-%d-%H%M-%S"

METRICS = ["hstar", "hff", "hffrand", "lmcut", "hlm", "hcg", "hcea"]

ROOT = os.path.abspath("downward-benchmarks")

from pyperplan.search import mcts
ALGORITHMS = [
    k for k,v in vars(mcts).items()
    if \
    k[0] != "_" and \
    type(v) is type and \
    issubclass(v, mcts.MCTS) and \
    v is not mcts.MCTS
] + ["gbfs","gbfs2","gbfs3","softmin","wastar5",]

VALID_REQUIREMENTS = set([":strips", ":typing"])

# https://github.com/python/cpython/blob/5a08e0fda4b3691332ebb845d36405e15ab45134/Python/initconfig.c#L138-L141
MAX_PYTHONHASHSEED = 4294967295

EXCLUDE = [
    "-sat",                     # ignore satisficing domains
    "-mco",                     # ignore mco domains
    "-adl",                     # ignore adl domains
    "unofficial",               # ignore downward-benchmarks/unofficial-reformulations
    ".git", # ignore downward-benchmarks/.git
]

allow_functions = False

def allow_fd_domains(args):
    VALID_REQUIREMENTS.add(":adl")
    VALID_REQUIREMENTS.add(":action-costs")
    VALID_REQUIREMENTS.add(":negative-preconditions")
    VALID_REQUIREMENTS.add(":equality")
    VALID_REQUIREMENTS.add(":conditional-effects")
    if "-sat" in args.exclude:
        args.exclude.remove("-sat")
    if "-adl" in args.exclude:
        args.exclude.remove("-adl")
    global allow_functions
    allow_functions = True
    pass


# based on the code used in fast downward

def _time_limit_in_seconds(limit:str) -> int:
    match = re.match(r"^(\d+)(s|m|h)?$", limit, flags=re.I)
    if not match:
        raise argparse.ArgumentTypeError(f"malformed time limit parameter: {limit}")
    time = int(match.group(1))
    suffix = match.group(2)
    if suffix is not None:
        suffix = suffix.lower()
    if suffix == "s":
        pass
    elif suffix == "m":
        time *= 60
    elif suffix == "h":
        time *= 3600
    return int(time)


def _memory_limit_in_bytes(limit:str) -> float:
    match = re.match(r"^(\d+)(k|m|g)?$", limit, flags=re.I)
    if not match:
        raise argparse.ArgumentTypeError(f"malformed memory limit parameter: {limit}")
    memory = int(match.group(1))
    suffix = match.group(2)
    if suffix is not None:
        suffix = suffix.lower()
    if suffix == "k":
        memory <<= 10
    elif suffix == "m":
        memory <<= 20
    elif suffix == "g":
        memory <<= 30
    return memory


def seed_int(string):
    try:
        seed = int(string)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))

    if not ( 0 < seed <= MAX_PYTHONHASHSEED ):
        raise argparse.ArgumentTypeError(f'Expected a seed value 0 < {seed} < {MAX_PYTHONHASHSEED}')

    return seed


def add_common_arguments(parser):
    parser.add_argument(
        "-s", "--seed",
        type=seed_int,
        default=42,
        help="Seed for the random number generator")
    parser.add_argument(
        "-l", "--loglevel",
        choices=["debug", "info", "warning", "error"],
        default="warning")
    parser.add_argument(
        "-d", "--debug",
        action="store_true",
        help="if present, do not remove the intermediate files (e.g. sas+ files) in /tmp/"
    )
    parser.add_argument("-b", "--build", default="release")


def add_instance_arguments(parser):
    parser.add_argument("domain", nargs="?")
    parser.add_argument("problem")


def add_planning_arguments(parser):

    parser.add_argument("--heuristics", default="hff", choices=["hff","hadd","hmax","gc","lff","hffpo","lffpo"], help="heuristics to use")
    parser.add_argument("--random", action="store_true", help="If true, use hFFrandom. Otherwise, use hFF. Ignored in other heuristics (hadd, hmax)")
    parser.add_argument("--n0"                      , type = int  , metavar = "int"   , default=10   , help=f"For hFFrandom, it samples n0 values. For hFF, n0 is simply used as a pseudocount."                                                    , )
    parser.add_argument("--exploration-coefficient" , type = float, metavar = "float" , default=None , help="Exploration coefficient c for UCB1/UCT c((2logN)/n)^0.5 . If None, it uses the variance as in Tesauro et al. UAI2010, σ(2logN)^0.5 ." , )
    parser.add_argument("--alpha"                   , type = float, metavar = "float" , default=0.5  , help=f"probability by which to choose top arm vs. next arm in TTTS algorithms.")
    parser.add_argument("--keep-dead-ends", action="store_true", help=f"If present, keep dead-ends (i.e., heursitics=inf) in the search tree.")

    parser.add_argument("--expansion-limit",  type=int, metavar="int", default=0, help=f"Set the maximum expansions.")
    parser.add_argument("--evaluation-limit", type=int, metavar="int", default=0, help=f"Set the maximum evaluations.")
    parser.add_argument("--generation-limit", type=int, metavar="int", default=0, help=f"Set the maximum generations.")
    parser.add_argument("--search-time-limit", type=_time_limit_in_seconds, default=0, help="search time limit")
    parser.add_argument("--search-memory-limit", type=_memory_limit_in_bytes, default="8g", help="search memory limit, measured by RSS")



planning_option_names   = [
    "heuristics",
    "random",
    "n0",
    "exploration_coefficient",
    "alpha",
    "keep_dead_ends",
]
planning_limit_option_names   = [
    "expansion_limit",
    "evaluation_limit",
    "generation_limit",
    "search_time_limit",
    "search_memory_limit",
]

from dataclasses import dataclass

@dataclass
class TaskId:
    """
    Used for idempotent experiment command generation
    """
    def output(self):
        """Specify the output pathname"""
        raise NotImplementedError()
    def done(self):
        return os.path.exists(self.output())


@dataclass
class PlanningTaskId(TaskId):
    """
    Used for idempotent experiment command generation for THTS planning algorithms (`run_planning.py`).
    """
    problem : str
    algorithm : str = "*"
    seed : Union[int,str] = "*"

    heuristics : str = "*"
    random : Union[bool,str] = "*"
    n0 : Union[int,str] = "*"
    exploration_coefficient : Union[float,str] = "*"
    alpha : Union[float,str] = "*"
    keep_dead_ends : Union[bool,str] = "*"

    def output(self):
        base, ext = os.path.splitext(self.problem)
        directory = base + ".data"
        os.makedirs(directory,exist_ok=True)
        return os.path.join(directory,
                            "-".join(map(str,
                                         ["planning",self.algorithm,self.seed]+
                                         [getattr(self,k) for k in planning_option_names]))+".json")




def get_domains(domains_dir,include,exclude):
    # Modeled on get_heurisics in planner.py.
    domains = []
    for dirname in os.listdir(domains_dir):
        dirname = os.path.join(domains_dir, dirname)
        if os.path.isdir(dirname):
            domains.append(dirname)
    return filter_domains(set(domains),include,exclude)


def filter_domains(domains,include,exclude):
    # Filter out domains with PDDL requirements beyond those supported by pyperplan
    # Need to handle both cases: (a) `domain.pddl` and (b) multiple sub-domain files
    unsupported_domains = set([])
    for domain in domains:
        # Just find the first file in this directory with "domain" in its filename
        # So basically the idea is, in the case of sub-domains, if one uses an unsupported requirement,
        # we don't do any subdomains from this domain (because most/all of them probably have the same requirement)
        domain_files = [ f for f in glob.glob(os.path.join(domain,"*domain*")) if os.path.isfile(f) ]
        if len(domain_files) == 0:
            print(f"domain {domain} does not have a domain file",file=sys.stderr)
            unsupported_domains.add(domain)
            continue
        domain_file = domain_files[0]
        if any([ (req not in VALID_REQUIREMENTS) for req in get_requirements(domain_file) ]) or \
           ((not allow_functions) and uses_functions(domain_file)):
            unsupported_domains.add(domain)
    domains -= unsupported_domains

    domain_names = set([x.split("/")[-1] for x in domains])

    # Validate specified subset of domains
    # I.e., find domains specified in user's subset that are actually not available

    if include:
        invalid_domains = set(include) - domain_names

        assert not invalid_domains, f"Valid domains:\n\t{sorted(domains)}\nInvalid domains:\n\t{sorted(invalid_domains)}"

        domain_names = set(include) & domain_names

    if exclude:
        domain_names = { d for d in domain_names if not any([ (keyword in d) for keyword in exclude])}

    return domain_names


def get_requirements(domain_filename):
    sexp = slurp(domain_filename,20)
    if sexp[2][0] == ":requirements":
        return sexp[2][1:]
    else:
        # old pddl files may not have requirements
        print(f"this file lacks :requirements : {domain_filename}",file=sys.stderr)
        return []


def uses_functions(domain_filename):
    f = open(domain_filename, "r")
    lines = f.readlines()
    f.close()
    for line in lines:
        if line.lstrip().startswith(";"):
            # Skip comments
            continue
        if ":functions" in line:
            return True
    return False


def get_problems(domains_dir, domain):
    all_pddl_files = glob.glob(os.path.join(domains_dir, domain, "*.pddl"))
    return list(filter(lambda this_file: "domain" not in os.path.basename(this_file), all_pddl_files))


def git_head():
    with open(os.path.join(os.path.dirname(__file__),"..",".git","refs","heads","main")) as f:
        commit = f.readline()
    return commit


def configure_logging(args):
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.loglevel.upper()),
        format="%(asctime)s %(levelname)-8s: %(message)s",
        stream=sys.stdout,
    )


class SignalInterrupt(Exception):
    """Raised when a signal handler was invoked"""
    def __init__(self,signal,frame):
        print("Received Signal",signal)
        self.signal = signal
        self.frame  = frame
        raise self
    pass

# signal.signal(signal.SIGXCPU,SignalInterrupt) # typical signal sent by a job scheduler
# signal.signal(signal.SIGUSR1,SignalInterrupt) # typical signal sent by a job scheduler
# signal.signal(signal.SIGUSR2,SignalInterrupt) # typical signal sent by a job scheduler
# signal.signal(signal.SIGINT,SignalInterrupt) # typical signal sent by a job scheduler
# signal.signal(signal.SIGTERM,SignalInterrupt) # typical signal sent by a job scheduler
# signal.signal(signal.SIGHUP,SignalInterrupt) # typical signal sent by a job scheduler


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--domains-dir",
        type=str,
        default=ROOT,
        help=f"directory containing 'airport', 'depot', etc. subfolders. Default: {ROOT}",
    )
    args = parser.parse_args()
    print(get_domains(args.domains_dir,[],EXCLUDE))
