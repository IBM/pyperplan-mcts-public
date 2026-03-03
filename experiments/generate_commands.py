#!/usr/bin/env python3

# Generate per-task commands for experiments

# Assumes that all PDDL files end in `.pddl`, and that all domain files include the string "domain" in their filename and that task/problem files do not.

import argparse
import argunparse
import os
import sys

from util import (
    METRICS,
    ALGORITHMS,
    ROOT,
    EXCLUDE,
    allow_fd_domains,
    PlanningTaskId,
    get_domains,
    get_problems,
    add_common_arguments,
    add_planning_arguments,
    planning_option_names,
    planning_limit_option_names,
    configure_logging,
)


def generate_commands_planning(domains):
    """
    num_seeds allows doing 10 or 100 trials of hffrand, but by default does a single trial of e.g. hff, lmcut, etc.
    """
    commands = []
    for domain in domains:
        problems = get_problems(args.root, domain)
        for problem in problems:
            if os.path.exists(problem+".blocked"):
                continue
            for algorithm in args.algorithms:
                taskid = PlanningTaskId(problem, algorithm, args.seed, **{k:v for k,v in vars(args).items() if k in planning_option_names})
                if (not taskid.done()) or args.force:
                    unparser = argunparse.ArgumentUnparser()
                    option_string = unparser.unparse_options({k.replace("_","-"):v for k,v in vars(args).items() if k in planning_option_names})
                    limit_unparser = argunparse.ArgumentUnparser()
                    limit_option_string = limit_unparser.unparse_options({k.replace("_","-"):v for k,v in vars(args).items() if k in planning_limit_option_names})
                    commands.append(f"python -OO ./run_planning.py {'--debug' if args.debug else ''} -l info --seed {args.seed} {algorithm} {problem} {option_string} {limit_option_string}")

    return commands


def main():

    configure_logging(args)

    if args.fd:
        allow_fd_domains(args)

    domains = get_domains(args.root,args.include,args.exclude)
    for d in domains:
        print("domain found:", d, file=sys.stderr)
    if args.mode == "heuristics":
        commands = generate_commands_heuristics(domains)
    elif args.mode == "planning":
        commands = generate_commands_planning(domains)
    elif args.mode == "parsing":
        commands = generate_commands_parsing(domains)
    else:
        raise ValueError("huh?")

    for this_command in commands:
        print(this_command)


fmt = argparse.ArgumentDefaultsHelpFormatter
parser = argparse.ArgumentParser(formatter_class=fmt)

# generic args
add_common_arguments(parser)

parser.add_argument("--force",
                    action="store_true",
                    help=("Rerun the experiments even if the output files exist. "))
parser.add_argument("--root", type=os.path.abspath, default=ROOT, help=f"directory containing the domain directories.")
parser.add_argument("--exclude", nargs="*", default=EXCLUDE, help="the domain names to exclude from the experiments.")
parser.add_argument("--include", nargs="*", help=("the domain names to include in the experiments even if they are filtered. "
                                                  "If unspecified, include everything."))


subparsers = parser.add_subparsers(title="subcommand", required=True)

_parser = subparsers.add_parser('planning', formatter_class=fmt,
                                help='Generate the commands for planning experiments (with `run_planning.py`)')

_parser.set_defaults(mode="planning")
_parser.add_argument("--fd",
                     action="store_true",
                     help=("when present, change the default domain filtering rule for fast downward; i.e., "
                           "allow total-cost, ADL, conditional-effects, etc."))
_parser.add_argument("--algorithms",
                     nargs="*",
                     default=ALGORITHMS,
                     choices=ALGORITHMS,
                     help=f"Specify the algorithms to run.")
add_planning_arguments(_parser)



args = parser.parse_args()


if __name__ == "__main__":
    main()
