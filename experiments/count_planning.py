#!/usr/bin/env python3

import os
import re
import subprocess
import argparse
import logging
import glob
import tqdm
import json
import numpy as np
import pandas as pd
import multiprocessing as mp
from matplotlib import pyplot as plt

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_info_columns', 500)

import fattrace

from util import (
    ALGORITHMS,
    ROOT,
    EXCLUDE,
    allow_fd_domains,
    PlanningTaskId,
    get_domains,
    get_problems,
    planning_option_names,
)

from loading import (
    add_to_name,
    ensure_directory_pathname,
    wait_all_results,
    load_files,
    parser,
    translate,
    order,
)

parser.add_argument("-s","--singleseed", action="store_true", help=f"if true, use the run from seed 23959 only")
parser.add_argument("--metrics", nargs="*", default=[], help=f"define the metric to limit")
parser.add_argument("--maxs", nargs="*", default=[], type=int, help=f"define the maximum range to count")
parser.add_argument("out", type=str, nargs="?", default="results.csv", help=f"output file name.")

args = parser.parse_args()

def main(df):

    options = ["algorithm", "domain", *planning_option_names]
    metrics = ["evaluations", "expansions", "generations", "elapsed", "solution_length", "rss", "above_init"]

    if args.singleseed:
        df = df[df["seed"] == 23959]

    # compute ipc agile score
    max_elapsed = 300
    if "elapsed" in args.metrics:
        max_elapsed = args.maxs[args.metrics.index("elapsed")]
    df["ipc"] = 1 - df["elapsed"].apply(np.log)/np.log(max_elapsed)
    df["ipc"] = df["ipc"].clip(0,1)

    # compute ipc sat score
    df.loc[df["solution_length"]==-1] = float("inf")
    best = df.groupby("problem_path")\
             .aggregate(
                 best_solution_length = ("solution_length","min")) \
             .reset_index()
    df = df.merge(best, on='problem_path')
    df["ipc_sat"] = df["best_solution_length"] / df["solution_length"]

    # prune runs that exceeded the limit
    df = df[["problem_path", "seed", "ipc", "ipc_sat", *options, *metrics]]
    for m, max in zip(args.metrics,args.maxs):
        assert m in metrics
        df = df[df[m] < max]

    # compute solved and ipc per seed, configuration, domain
    df = df.groupby(options+["seed"])\
           .aggregate(
               above_init  = ("above_init","sum"),
               evaluations = ("evaluations","sum"),
               solved  = ("problem_path","count"),
               ipc     = ("ipc","sum"),
               ipc_sat = ("ipc_sat","sum")) \
           .reset_index()

    # compute the rate where h is larger than h_init
    df["above_rate"] = df["above_init"] / df["evaluations"]

    # Average solved and ipc over seeds.
    #
    # Important implementation note:
    # The number of seeds that are actually loaded into df may differ across domains and configurations.
    # This is because unsolved data points are removed from df because ipc and solved are additive entities.
    # This is ok in a single seed case, but causes problems when we want to compute the mean.
    #
    # Imagine that we ran 5 seeds, but 2 failed, so df contains 3 data points.
    # Failed instances should count as 0 in solved and ipc.
    # However, if we naively use .mean(), we end up dividing the sum by 3 rather than 5.
    #
    # In addition, different algorithms use different number of seeds:
    # Determinisitc algorithms use only 1 seed, # while randomized algorithms use 5 seeds.
    #
    # The approach taken here is therefore to count the number of seeds for each algorithm,
    # assuming that all algorithms solved at least 1 instance over the entire benchmark and entire configurations.
    # then divide the sum of solved & ipc with the number of seeds.
    num_seeds = df[["algorithm","seed"]]\
        .drop_duplicates()\
        .groupby(["algorithm"])\
        .aggregate(num_seeds = ("seed", "count"))\
        .reset_index()
    # assert len(num_seeds[["num_seeds"]].drop_duplicates()) == 2 # 1 (det algos) or 5 (non-det algos)
    # sum over seeds
    df = df.groupby(options)\
           .aggregate(
               max_solved = ("solved","max"),
               min_solved = ("solved","min"),
               solved = ("solved","sum"),
               #
               max_ipc    = ("ipc","max"),
               min_ipc    = ("ipc","min"),
               ipc    = ("ipc","sum"),
               #
               max_ipc_sat    = ("ipc_sat","max"),
               min_ipc_sat    = ("ipc_sat","min"),
               ipc_sat    = ("ipc_sat","sum"),
               #
               above_rate = ("above_rate","sum"),
           ) \
           .reset_index()
    df["width_solved"] = df["max_solved"]-df["min_solved"]
    df["width_ipc"] = df["max_ipc"]-df["min_ipc"]
    df["width_ipc_sat"] = df["max_ipc_sat"]-df["min_ipc_sat"]

    df = df.merge(num_seeds, on='algorithm')

    df['solved'] = df['solved'] / df['num_seeds']
    df['ipc'] = df['ipc'] / df['num_seeds']
    df['ipc_sat'] = df['ipc_sat'] / df['num_seeds']
    df['above_rate'] = df['above_rate'] / df['num_seeds']

    # assign table ids for easy filtering

    # table 1 --- scale-invariant ecai24
    df["table1"] = False
    df.loc[(df["exploration_coefficient"].isin([0.5,1.0])) &
           (df["algorithm"].isin(["UCT",
                                  "UCTStar",
                                  "NormalizedUCT",
                                  "NormalizedUCTStar",
                                  "UCTV"])),
           "table1"] = True
    df.loc[df["algorithm"].isin(["UCTNormal",
                                 "UCTNormalStar",
                                 "UCTNormal2",
                                 "UCTNormal2Star",
                                 "TTTTNormal",
                                 "TTTTNormalStar",
                                 "gbfs",
                                 "wastar5",
                                 "softmin",]), "table1"] = True

    # table 2 --- extreme-mcts aaai26
    df["table2"] = False
    df.loc[(df["exploration_coefficient"] == 1.0) &
           (df["algorithm"].isin(["UCT",
                                  "UCTStar"])),
           "table2"] = True
    df.loc[df["algorithm"].isin(["gbfs",
                                 "UCTNormal",
                                 "UCTNormalStar",
                                 "UCTNormal2",
                                 "UCTNormal2Star",
                                 "UCTUniform",
                                 "CHKUniform",
                                 "UCTNormal2Plus",
                                 "MaxSearch",
                                 "RobustUCT",
                                 "ThresholdAscent",]), "table2"] = True

    df["table3"] = False
    df["table4"] = False
    df["table5"] = False
    df["table6"] = False
    df["table7"] = False
    df["table8"] = False
    df["table9"] = False
    df["table10"] = False
    df["table11"] = False
    df["table12"] = False
    df["table13"] = False
    df["table14"] = False
    df["table15"] = False
    df["table16"] = False
    df["table17"] = False

    # assign an id to each configuration

    configurations = df[["algorithm",*planning_option_names]].drop_duplicates()
    configurations["id"] = range(len(configurations))
    df = pd.merge(left = df, right = configurations)

    df["year"] = df["domain"].apply(extract_year)
    df["domain"] = df["domain"].apply(translate)
    df["algorithm_order"] = df["algorithm"].apply(order)
    df["algorithm"] = df["algorithm"].apply(translate)
    df["heuristics_order"] = df["heuristics"].apply(order)
    df["heuristics"] = df["heuristics"].apply(translate)
    df = df.reindex(sorted(df.columns), axis=1)
    df.to_csv(args.out)
    return


import re
def extract_year(domname):
    r = re.search(r'([0-9][0-9])', domname)
    if r is None:
        return ""
    else:
        return r.group(1)

if __name__ == "__main__":
    try:
        print(f"running with {len(os.sched_getaffinity(0))} processes")
        with mp.Pool(len(os.sched_getaffinity(0))) as p:
            df = load_files(p,args)
            main(df)
    except:
        fattrace.format()

