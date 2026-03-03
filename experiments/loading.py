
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
from collections import defaultdict
from textwrap import wrap
from itertools import repeat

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

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=str, default=ROOT, help=f"directory containing domain directories.")
parser.add_argument("--exclude", nargs="*", default=EXCLUDE, help="the domain names to exclude from the results.")
parser.add_argument("--include", nargs="*", help="the domain names to include in the results. If unspecified, include everything.")
parser.add_argument("-f", "--force", action="store_true", help=f"if present, overwrite the existing results. Otherwise skip the generation")
parser.add_argument("--disable-cache", action="store_true", help=f"if present, load all json files and rebuild the cached datatable.")
parser.add_argument("--include-failed", action="store_true", help=f"if present, plot failed instances on the borders")

def load(args_logfile):         # for parallel speedup with imap_unordered
    args, logfile = args_logfile
    with open(logfile,"r") as f:
        try:
            record = json.load(f)
        except json.decoder.JSONDecodeError:
            print(f"malformed json file: {logfile}")
            os.remove(logfile)
            return None
    if ("solution_length" not in record) or (record["solution_length"] < 0):
        if args.include_failed:
            for m in args.metrics:
                record[m] = float("inf")
        else:
            return None
    if record["exploration_coefficient"] is None:
        record["exploration_coefficient"] = 1.0
    # reduce memory usage
    for k in {"commit","domain_path","sha1","solution"}: # ,"problem_path" --- we should not remove this; this is like an id
        if k in record:
            del record[k]
    return pd.Series(record)


def load_files(p, args, *options,**kw_options):
    cache = os.path.join(args.root, "df.parquet")
    if os.path.exists(cache) and not args.disable_cache:
        print(f"loading cached dataframe {cache}")
        return pd.read_parquet(cache)
    logfiles = []
    lazy_results = []
    # allow_fd_domains(args)
    for domain in get_domains(args.root,args.include,args.exclude):
        for problem in get_problems(args.root, domain):
            lazy_results.append(
                p.apply_async(
                    glob.glob, (PlanningTaskId(problem, *options, **kw_options).output(),)))
    for result in tqdm.tqdm(lazy_results, desc="listing logfiles..."):
        logfiles.extend(result.get())

    series_list = []

    with tqdm.tqdm(total=len(logfiles), desc=f"loading logfiles...") as pbar:
        for r in p.imap_unordered(load,zip(repeat(args), logfiles),chunksize=mp.cpu_count()):
            if r is not None:
                series_list.append(r)
            pbar.update()

    print(f"making a dataframe...")
    df = pd.DataFrame(series_list)

    print(f"writing to the cache file {cache} ...")
    df.to_parquet(cache,compression="gzip")
    return df




# utilities

def add_to_name(path,string):
    name, ext = os.path.splitext(path)
    return name+string+ext


def ensure_directory_pathname(path):
    path1, path2 = os.path.split(path)
    if path2 == "":             # if the directory path ends with /
        return path1 + "-plot"
    else:                       # if the directory path does not ends with /
        return path + "-plot"


def wait_all_results(lazy_results):
    for result in tqdm.tqdm(lazy_results):
        try:
            result.get()
        except:
            fattrace.format(exit=False)
    pass


def finite_min(args,array : np.ndarray):
    array = array[np.isfinite(array)]
    return min(max(args.min, array.min()),args.max)


def finite_max(args,array : np.ndarray):
    array = array[np.isfinite(array)]
    return min(max(args.min, array.max()),args.max)


def compute_log_statistics(df):
    # compute logscale standard deviation
    df["metric"] = df["metric"].apply(np.log)
    group = df.groupby(["domain","problem","algorithm",*planning_option_names],as_index=False)
    avg = group.mean() # average over seeds
    std = group.std()  # stdev over seeds
    std = std.fillna(0)
    avg["metric"] = avg["metric"].apply(np.exp)
    std["metric"] = std["metric"].apply(np.exp)
    return avg, std


def inc(value=None):
    if value is not None:
        inc.c = value-1
    inc.c += 1
    return inc.c
inc.c = 0

translations = {
    # python-based implementations
    # algorithms: traditional priority-queue
    "gbfs" : ("GBFS",inc()),
    "gbfs2" : ("GBFSbucket",inc()),
    "softmin" : ("Softmin-Type(h)",inc()),
    # algorithms: bounded support
    "UCT" : ("GUCT",inc()),
    "UCTStar" : ("*",inc()),
    "NormalizedUCT" : ("-01",inc()),
    "NormalizedUCTStar" : ("*-01",inc()),
    "UCTV" : ("-V",inc()),
    # algorithms: gaussian baseline
    "UCTNormal" : ("-Normal",inc()),
    "UCTNormalStar" : ("*-Normal",inc()),
    "UCTNormal2" : ("-Normal2",inc()),
    "UCTNormal2Star" : ("*-Normal2",inc()),
    # algorithms: SR baseline
    "TTTTNormal" : ("TTTS-Normal",inc()),
    "TTTTNormalStar" : ("TTTS-Normal*",inc()),
    # algorithms: extreme baseline
    "UCTPlus" : ("+",inc()),
    "UCTNormalPlus" : ("+-Normal",inc()),
    "UCTNormal2Plus" : ("+-Normal2",inc()),
    "TTTTNormalPlus" : ("TTTS-Normal+",inc()),
    # algorithms: extreme
    "UCTPower" : ("-Pow",inc()),
    "UCTUniform" : ("-Uni",inc()),
    # algorithms: extreme experimental
    "UCTPower2" : ("-Pow2",inc()),
    "UCTUniform2" : ("-Uni2",inc()),
    # CHK
    "CHKNormal" : ("CHKN",inc()),
    "CHKNormalStar" : ("CHKN*",inc()),
    "CHKNormalPlus" : ("CHKN+",inc()),
    "CHKUniform" : ("CHKU",inc()),
    "CHKUniformStar" : ("CHKU*",inc()),
    "CHKUniformPlus" : ("CHKU+",inc()),
    "CHKPower" : ("CHKP",inc()),

    "MaxSearch" : ("MaxSearch",inc()),
    "RobustUCT" : ("RobustUCT",inc()),
    "ThresholdAscent" : ("ThresholdAscent",inc()),

    # lapkt implementations
    "apxnovelty" : ("ApxNovelty/fd",inc()),
    "apxnoveltytarski" : ("ApxNovelty/tarski",inc()),
    "bfwslapktff" : ("f5/lapkt/ff",inc()),
    "bfwslapktfd" : ("f5/lapkt/fd",inc()),
    "bfwslapkttarski" : ("f5/lapkt/tarski",inc()),
    "dualbfwsff" : ("DualBFWS/lapkt/ff",inc()),
    "dualbfwsfd" : ("DualBFWS/lapkt/fd",inc()),
    "dualbfwstarski" : ("DualBFWS/lapkt/tarski",inc()),
    "noveltyfb" : ("NoveltyFB",inc()),

    # fd bfws
    **{f"bfwsfdf{i}" : (f"f{i}/fd",inc())
       for i in range(1,9)},
    # algorithms: fast downward
    "gbfs3" : ("GBFS",inc()),
    "wastar5" : ("WA*(w=5)",inc()),
    "lama" : ("LAMA",inc()),
    "softmin" : ("Softmin-Type(h)",inc()),
    "softlama" : ("SM-Type-LAMA",inc()),
    "decstar" : ("DecStar",inc()),
    "nolan" : ("NOLAN",inc()),

    "ucb1normal2" : ("N2",inc()),

    "lamaeager"       : ("LAMAe",inc()),
    "lamabfws"        : ("BFWS+LAMAe",inc()),
    "ucb1normal2n"    : ("N2DTC+BFWS",inc()),
    "ucb1normal2lama" : ("N2DTC+LAMAe",inc()),

    # mcts variants
    "ucb1normal2nl" : ("N2nl",inc()),
    "ucb1normal2nla" : ("N2nla",inc()),
    "ucb1normal2nlaps" : ("N2nlaps",inc()),
    "ucb1normal2nlapsb" : ("N2nlapsb",inc()),
    "ucb1normal2nlapsb2" : ("N2nlapsb2",inc()),
    "ucb1normal2nlapsb3" : ("Nεbula",inc()),
    "ucb1normal2nlapsb4" : ("N2nlapsb4",inc()),

    **{f"ucb1normal2nlapsb3+{i}":(f"N2nlapsb3+{i}",inc())
      for i in range(1,10)},
    "ucb1normal2n6" : ("N2n(f6)",inc()),
    "ucb1normal2nolan" : ("N2nolan",inc()),

    "ucb1uniform" : ("Uni",inc()),

    # heuristics
    "hff" : ("$\\ff$",inc(0)),
    "hadd" : ("$\\hadd$",inc()),
    "hmax" : ("$\\hmax$",inc()),
    "hcea" : ("$\\ce$",inc()),
    "hcg" : ("$\\cg$",inc()),
    "gc" : ("$\\gc$",inc()),
    "hffpo" : ("$\\ff$+PO",inc()),
    "lff" : ("$\\ff$+DE",inc()),
    "lffpo" : ("$\\ff$+DE+PO",inc()),
    #
    "exploration_coefficient" : ("c",0),
    "fixed":("σ_0",0),
    "relative":("hσ_0",1),
    "parent":("σ_p",2),
    #
    "false":("off",0),
    "true":("on",1),
    #
    "disabled":("-",0),
    "depth":("d",1),
    "candidates":("cpe",2),
    #
    # "disabled":("",0),
    "prioritized":("pri",1),
    "alternating":("alt",2),
    #
    "deterministic":("det",0),
    "random":("rnd",1),
    #
    "pipesworld-notankage" : ("pipes-nt",0),
    "pipesworld-tankage" : ("pipes-t",0),
    "data-network":("data-net",0),
    "organic-synthesis":("org-syn",0),
    "quantum-layout":("quantum",0),
    "recharging-robots":("recharging",0),
    "ricochet-robots":("ricochet",0),
    "rubiks-cube":("rubiks",0),
}

def translate(name):
    name = str(name)

    match = re.match("(.*)-(split|strips|adl|(sat|opt|agl|mco)[0-9][0-9])", name)
    if match:
        return translate(match.group(1))
    elif name in translations:
        return translations[name][0]
    else:
        return name

def order(name):
    if isinstance(name, float):
        return name
    elif isinstance(name, int):
        return name
    name = str(name)
    if name in translations:
        return translations[name][1]
    else:
        return 0

