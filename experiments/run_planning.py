#! /usr/bin/env python3

# Perform planning experiments to compare GBFS with MCTS using various heuristics

# IMPORTANT
#
# For REPRODUCIBILITY, you MUST see the note at the top of `experiment.py` about exporting PYTHONHASHSEED.

import argparse
import json
import logging
import os
from numpy.random import default_rng
import sys
import time
import multiprocessing as mp

from pyperplan.heuristics.relaxation import hFFHeuristic, hAddHeuristic, hMaxHeuristic
from pyperplan.heuristics.goal_count import GoalCountHeuristic
from pyperplan.heuristics.wrapper    import lazy, preferred_op
from pyperplan.planner import _ground, _parse, find_domain
from pyperplan.search import mcts, a_star
from pyperplan.search.search_stat import SearchLimit, SearchResult
from util import (
    ALGORITHMS,
    git_head,
    PlanningTaskId,
    add_common_arguments,
    add_planning_arguments,
    add_instance_arguments,
    planning_option_names,
    configure_logging,
    SignalInterrupt,
)

# Parse arguments
fmt = argparse.ArgumentDefaultsHelpFormatter
parser = argparse.ArgumentParser(formatter_class=fmt)
parser.add_argument("algorithm",choices=ALGORITHMS)

add_instance_arguments(parser)
add_common_arguments(parser)
add_planning_arguments(parser)

parser.add_argument("--validate", action="store_true", help="validate returned solution",)
parser.add_argument("--force", action="store_true", help="force running the planner even if the log file exists",)

args = parser.parse_args()

class StandardGBFS:
    def __init__(self,*args,**kwargs):
        self.args = args
        self.kwargs = kwargs
    def search(self,*more_args, **more_kwargs):
        return a_star.greedy_best_first_search(*self.args,*more_args,**self.kwargs,**more_kwargs)

class BucketGBFS:
    def __init__(self,*args,**kwargs):
        self.args = args
        self.kwargs = kwargs
    def search(self,*more_args, **more_kwargs):
        return a_star.greedy_best_first_search_bucket(*self.args,*more_args,**self.kwargs,**more_kwargs)


def main():
    # For JSON serialization
    report = dict()

    configure_logging(args)

    # report["commit"] = git_head()

    # Find domain if unspecified
    args.problem = os.path.abspath(args.problem)
    if args.domain is None:
        args.domain = find_domain(args.problem)
    else:
        args.domain = os.path.abspath(args.domain)
    domain_name = args.domain.split("/")[-2]
    problem_name = args.problem.split("/")[-1].split(".")[0]
    report["domain"] = domain_name
    report["problem"] = problem_name
    report["domain_path"] = args.domain
    report["problem_path"] = args.problem
    report["algorithm"] = args.algorithm
    report["seed"] = args.seed
    report["expansion_limit"] = args.expansion_limit
    report["generation_limit"] = args.generation_limit
    report["evaluation_limit"] = args.evaluation_limit
    report["search_time_limit"] = args.search_time_limit
    report["search_memory_limit"] = args.search_memory_limit

    more_options = {k:v for k,v in vars(args).items()
                    if k in planning_option_names}

    report.update(more_options)

    limit = SearchLimit(
        ## Ensure searching for a certain length.
        # note: if all values are 0, it stops the search immediately.
        min_expansions  = args.expansion_limit, # default = 0
        min_generations = args.generation_limit, # default = 0
        min_evaluations = args.evaluation_limit, # default = 0, typical = 10000
        min_elapsed     = args.search_time_limit, # default = 0, typical = 300
        min_rss         = 0,
        ## set a hard limit
        # rss is a hard limit
        max_rss         = args.search_memory_limit)

    output = PlanningTaskId(args.problem, args.algorithm, args.seed, **more_options).output()
    try:
        with open(output,"r") as f:
            old_report = json.load(f)
        if not args.force:
            logging.info(f"logfile exists, I skip this experiment: {output}")
            return
    except FileNotFoundError:
        logging.info(f"logfile does not exist, I rerun this experiment: {output}")
    except json.decoder.JSONDecodeError:
        logging.info(f"logfile is corrupted, I rerun this experiment: {output}")

    logging.info(f"running an experiment with the following hyperparameters: {json.dumps(report,indent=4)}")
    logging.info(f"to reproduce, run:")
    logging.info(' '.join(sys.argv))

    if os.path.exists(args.problem+".blocked"):
        logging.info(f"parsing + grounding did not finish within the time limit in the past runs.")
        return

    if args.algorithm in {"softmin","gbfs3","wastar5"}:
        return run_kuroiwa(output, report)

    time0 = time.time()
    problem = _parse(args.domain, args.problem)
    time1 = time.time()
    report["parsing_elapsed"] = time1-time0
    logging.info(f"parsing time: {report['parsing_elapsed']}")

    task = _ground(problem)
    time2 = time.time()
    report["grounding_elapsed"] = time2-time1
    logging.info(f"grounding time:{report['grounding_elapsed']}")

    # Initialize RNG
    rng = default_rng(args.seed)
    if "ff" in args.heuristics:
        if args.random:
            heuristic = hFFHeuristic(task,rng)
        else:
            heuristic = hFFHeuristic(task)
    elif "add" in args.heuristics:
        assert not args.random
        heuristic = hAddHeuristic(task)
    elif "max" in args.heuristics:
        assert not args.random
        heuristic = hMaxHeuristic(task)
    elif args.heuristics == "gc":
        assert not args.random
        heuristic = GoalCountHeuristic(task)

    if args.heuristics.endswith("po"):
        heuristic = preferred_op(heuristic)
    if args.heuristics[0] == "l":
        heuristic = lazy(heuristic)

    # Select algorithm
    if args.algorithm == "gbfs":
        # standard gbfs: special case
        algorithm = StandardGBFS(task, heuristic, **more_options)
    elif args.algorithm == "gbfs2":
        # bucket_based gbfs: special case
        algorithm = BucketGBFS(task, heuristic, **more_options)
    else:
        algorithm = getattr(mcts,args.algorithm)(task, evaluator=heuristic, rng=rng, **more_options)

    # Perform the search
    try:
        results = algorithm.search(limit=limit)

        logging.info(f"Expansions: {results.expansions}")
        logging.info(f"Generations: {results.generations}")
        logging.info(f"Evaluations: {results.evaluations}")
        logging.info(f"Elapsed: {results.elapsed}")
        report["expansions"] = results.expansions
        report["generations"] = results.generations
        report["evaluations"] = results.evaluations
        report["elapsed"] = results.elapsed
        report["rss"] = results.rss
        report["h_init"] = results.h_init
        report["h_hwm"] = results.h_hwm
        report["above_init"] = results.above_init
        if results.goal_node is None:
            logging.warning("No solution was found within limits")
        else:
            solution = results.goal_node.extract_solution()
            logging.info(f"Plan length: {len(solution)}")
            solution_op_names = list()
            logging.info(f"Plan:")
            for op in solution:
                solution_op_names.append(op.name)
                logging.info(op.name)
            report["solution_length"] = len(solution)
            report["solution"] = solution_op_names

    except Exception as e:
        import fattrace
        fattrace.format(include_external=True)
        # it may die here due to memory limit
        logging.error(f"Error: {e}")
        report["errored"] = True
        report["errormsg"] = str(e)

        import traceback
        type, value, tb = sys.exc_info()
        frame = traceback.extract_tb(tb)[-1]
        report["errorfile"] = frame.filename
        report["errorline"] = frame.lineno


    save_output(output,report)


def save_output(output,report):
    logging.info(f"Writing to the output: {output}")
    with open(output,"w") as out:
        json.dump(report, out, indent=4)


import shutil
import subprocess
import tempfile
import re
import time

def files(d):
    logging.info(f"tmpdir is {d}")
    domfile = os.path.join(d,"dom")
    prbfile = os.path.join(d,"prb")
    logging.info(f"copying domain file to {d}: {domfile}")
    t1 = time.time()
    shutil.copy(args.domain,domfile)
    t2 = time.time()
    logging.info(f"done. {t2-t1} seconds")
    logging.info(f"copying problem file to {d}: {domfile}")
    t1 = time.time()
    shutil.copy(args.problem,prbfile)
    t2 = time.time()
    logging.info(f"done. {t2-t1} seconds")
    outfile = os.path.join(d,"out")
    errfile = os.path.join(d,"err")
    plnfile = os.path.join(d,"pln")
    sasfile = os.path.join(d,"sas")
    return domfile, prbfile, outfile, errfile, plnfile, sasfile


def stat(regexp,string,cast):
    match = re.search(regexp, string)
    if match is None:
        return -1
    return cast(match.group(1))


def read_contents(outfile, errfile):
    with open(outfile, "r") as out:
        log_content = out.read()
        print(log_content)
    with open(errfile, "r") as err:
        err_content = err.read()
        print(err_content)
    return log_content, err_content


def parse_fd_output(log_content, err_content, report):

    # Translator variables: 536
    # Translator derived variables: 0
    # Translator facts: 1182
    # Translator goal facts: 5
    # Translator mutex groups: 0
    # Translator total mutex groups size: 0
    # Translator operators: 6133
    # Translator axioms: 0
    # Translator task size: 44913
    # Translator peak memory: 284108 KB
    # Writing output... [0.040s CPU, 0.039s wall-clock]
    # Done! [0.670s CPU, 0.672s wall-clock]

    report["translate_elapsed"] = stat(r'Done! \[[\d.]+s CPU, ([\d.]+)s wall-clock\]' , log_content , float)
    report["variables"] = stat(r'Translator variables: (\d+)'         , log_content , int)
    report["facts"]     = stat(r'Translator facts: (\d+)'             , log_content , int)
    report["derived"]   = stat(r'Translator derived variables: (\d+)' , log_content , int)
    report["operators"] = stat(r'Translator operators: (\d+)'         , log_content , int)
    report["mutex"]     = stat(r'Translator mutex groups: (\d+)'      , log_content , int)
    report["goals"]     = stat(r'Translator goal facts: (\d+)'        , log_content , int)

    # [preprocess t=0.016985s, 6740 KB] Preprocessor variables: 22
    # [preprocess t=0.016992s, 6740 KB] Preprocessor facts: 57
    # [preprocess t=0.017000s, 6740 KB] Preprocessor derived variables: 0
    # [preprocess t=0.017007s, 6740 KB] Preprocessor operators: 80
    # [preprocess t=0.017014s, 6740 KB] Preprocessor mutex groups: 127
    # [preprocess t=0.017026s, 6740 KB] Preprocessor task size: 925
    # [preprocess t=0.017033s, 6740 KB] Writing output...
    # [preprocess t=0.018102s, 6740 KB] done
    # [preprocess t=0.018124s, 6740 KB] Preprocessor elapsed time: 0.018131s
    # [preprocess t=0.018195s, 6740 KB] Dtor: timer

    report["preprocess_elapsed"] = stat(r'Preprocessor elapsed time: ([\d.]+)s', log_content , float)
    if report["preprocess_elapsed"] != -1:
        report["variables"] = stat(r'Preprocessor variables: (\d+)'         , log_content , int)
        report["facts"]     = stat(r'Preprocessor facts: (\d+)'             , log_content , int)
        report["derived"]   = stat(r'Preprocessor derived variables: (\d+)' , log_content , int)
        report["operators"] = stat(r'Preprocessor operators: (\d+)'         , log_content , int)
        report["mutex"]     = stat(r'Preprocessor mutex: (\d+)'             , log_content , int)

    # [t=0.00199051s, 8932 KB] Plan length: 11 step(s).
    # [t=0.00199051s, 8932 KB] Plan cost: 11
    # [t=0.00199051s, 8932 KB] Expanded 16 state(s).
    # [t=0.00199051s, 8932 KB] Reopened 0 state(s).
    # [t=0.00199051s, 8932 KB] Evaluated 115 state(s).
    # [t=0.00199051s, 8932 KB] Evaluations: 115
    # [t=0.00199051s, 8932 KB] Generated 137 state(s).
    # [t=0.00199051s, 8932 KB] Dead ends: 4 state(s).
    # [t=0.00199051s, 8932 KB] Number of registered states: 115
    # [t=0.00199051s, 8932 KB] Int hash set load factor: 115/128 = 0.898438
    # [t=0.00199051s, 8932 KB] Int hash set resizes: 7
    # [t=0.00199051s, 8932 KB] Search time: 0.000994471s
    # [t=0.00199051s, 8932 KB] Total time: 0.00199051s

    report["expansions"]      = stat(r'Expanded (\d+) state', log_content, int)
    report["evaluations"]     = stat(r'Evaluated (\d+) state', log_content, int)
    report["generations"]     = stat(r'Generated (\d+) state', log_content, int)
    report["search_elapsed"]  = stat(r'Search time: ([\d.]+)s', log_content, float)
    report["search_rss"]      = stat(r'Peak memory: (\d+) KB', log_content, lambda x: int(x)*1024)

    report["total_elapsed"]  = stat(r'Total time: ([\d.]+)s', log_content, float)

    report["unsatisfiable"] = 'Completely explored state space' in log_content

    report["eval_sec"]     = report["evaluations"]/max(0.1,report["search_elapsed"])
    report["exp_sec"]      = report["expansions"]/max(0.1,report["search_elapsed"])
    report["gen_sec"]      = report["generations"]/max(0.1,report["search_elapsed"])
    report["rss_eval"]      = report["search_rss"]/max(1,report["evaluations"])
    report["rss_gen"]      = report["search_rss"]/max(1,report["generations"])
    report["rss_exp"]      = report["search_rss"]/max(1,report["expansions"])

    # standard error output from timeout/timeout
    # FINISHED CPU 0.11 MEM 254216 MAXMEM 254216 STALE 0
    # <time name="ALL">150</time>
    report["elapsed"]         = stat(r'CPU ([\d.]+)', err_content, float)
    report["rss"]             = stat(r'MAXMEM (\d+)', err_content, lambda x: int(x)*(2**10)) # kB -> B

    report["sha1"]         = stat(r'Fast Downward build ([0-9a-f]{8})', log_content, str)
    pass


def parse_plan(plnfile, report):
    if os.path.exists(plnfile):
        with open(plnfile, 'r') as f:
            lines = f.readlines()
            report["solution"] = tuple([line.strip() for line in lines if line.strip()[0] != ';']) # Ignore comments
    pass


HEURISTICS = {"hff":"ff(transform=adapt_costs(one))",
              "lff":"ff(transform=adapt_costs(one))",
              "hffpo":"ff(transform=adapt_costs(one))",
              "lffpo":"ff(transform=adapt_costs(one))",
              "hadd":"add(transform=adapt_costs(one))",
              "hmax":"hmax(transform=adapt_costs(one))",
              "hlm":"landmark_sum(lm_reasonable_orders_hps(lm_rhw()),transform=adapt_costs(one))",
              "hcg":"cg(transform=adapt_costs(one))",
              "hcea":"cea(transform=adapt_costs(one))",
              "gc":"goalcount(transform=adapt_costs(one))"}

def run_kuroiwa(output, report):
    with tempfile.TemporaryDirectory(prefix="mcts.",delete=(not args.debug)) as d:
        domfile, prbfile, outfile, errfile, plnfile, sasfile = files(d)
        h = HEURISTICS[args.heuristics]
        if args.heuristics[0] == "l":
            algo="lazy"
        else:
            algo="eager"
        if args.algorithm == "wastar5":
            queue = "single(sum([g(), weight(h, 5)]))"
        else:
            queue = "single(h)"
        if args.heuristics.endswith("po"):
            queue += f", single(h,pref_only=true)"
        if args.algorithm == "softmin":
            queue += f", softmin_type_based([h, g()], ignore_size=true, random_seed={args.seed})"
        with open(outfile, "w") as out, \
             open(errfile, "w") as err:
            try:
                subprocess.run([
                    "../timeout/timeout",
                    "--timelimit", str(int(args.search_time_limit)),
                    "--memlimit-rss", str(args.search_memory_limit//(2**10)),
                    "python3",
                    "../downward-mcts/fast-downward.py",
                    # limit this just in case timeout has failed
                    "--translate-time-limit", str(int(args.search_time_limit)),
                    # we do not use this option because the planner terminates without emitting the statistics
                    # "--search-time-limit", str(int(args.search_time_limit)),
                    # we do not limit memory
                    "--overall-memory-limit", str(args.search_memory_limit//(2**20)),
                    "--build", args.build,
                    "--plan-file", plnfile,
                    "--sas-file", sasfile,
                    *(["--transform-task", "preprocess",] if args.h2 == "true" else []),
                    domfile,
                    prbfile,
                    "--evaluator", f'h={h}',
                    "--search", (f'{algo}('+
                                 f'alt([{queue}],boost=100),'+
                                 (f'check_goal_early=true,' if algo=="eager" else "")+
                                 f'cost_type=one,'+
                                 f'min_time={int(args.search_time_limit)},'+
                                 f'min_eval={int(args.evaluation_limit)},'+
                                 f'min_gen={int(args.generation_limit)},'+
                                 f'min_exp={int(args.expansion_limit)}'+
                                 f')'),
                ], stdout=out, stderr=err, check=True)
                print("Execution completed successfully.")
            except subprocess.CalledProcessError as e:
                print(f"Error: {e}")
            finally:
                log_content, err_content = read_contents(outfile, errfile)

        parse_fd_output(log_content, err_content, report)
        parse_plan(plnfile, report)
        save_output(output, report)


if __name__ == "__main__":
    try:
        main()
    except:
        import fattrace
        fattrace.format()

