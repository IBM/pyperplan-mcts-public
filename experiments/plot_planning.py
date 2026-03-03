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
from collections import defaultdict
from textwrap import wrap

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_info_columns', 500)

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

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
    compute_log_statistics,
    finite_min, finite_max,
    parser,
    translate,
    order,
)

parser.add_argument("--algorithms1", nargs="*", default=ALGORITHMS, choices=ALGORITHMS,
                    help=(
                        "Algorithms to plot. "
                    ))
parser.add_argument("--algorithms2", nargs="*", default=[], choices=ALGORITHMS,
                    help=(
                        "Algorithms to compare against algorithms1. "
                        "In the scatter plot, when not supplied, it plots all NxN/2 algorithm combinations."
                        "Otherwise, it plots NxM combinations where M is the size of algorithms2."
                    ))
parser.add_argument("-s","--singleseed", action="store_true", help=f"if true, use the run from seed 23959 only")
parser.add_argument("--metrics", default=["evaluations"], nargs="*", help=f"define the metric to plot")
parser.add_argument("--modes", default=["scatter1"], nargs="*",
                    choices=["scatter1",
                             "scatter2",
                             "scatter3",
                             "histogram2",
                             "histogram3",
                             ], help=f"define the type of the plot")
parser.add_argument("--prefix", default="hist", help=f"tag that is prepended to the histogram plot file names")
parser.add_argument("--maxs", default=[10000], nargs="*", type=int, help=f"define the maximum range to plot for each metric (specify the same number as the metric)")
parser.add_argument("--mins", default=[20], nargs="*", type=int, help=f"define the maximum range to plot for each metric (specify the same number as the metric)")
parser.add_argument("--bins", default=100, type=int, help=f"Define the number of bins in the histogram. Relevant only in novelty_occupancy mode")
parser.add_argument("--xscale", default="log", choices=["log","linear"], help=f"xscale for histograms")

args = parser.parse_args()

if not args.algorithms2:
    args.algorithms2 = args.algorithms1 # make a NxN matrix

def cleanup(df):

    if args.limit_rss:
        df = df[df["rss"] < 8589934592]

    df = df[["domain","problem","algorithm",args.metric,"seed", *planning_option_names]]

    df = df.rename({args.metric:"metric"},axis="columns")

    return df


def bases(configurations):
    """
    Yields base configurations, which are the spotlights of the plots.
    Base configurations are those that are specified in --argorithms1
    """
    for _,c1 in configurations.iterrows():
        if c1["algorithm"] in args.algorithms1:
            yield c1


def neighbors(configurations, c1, ignore=["heuristics", "h2"]):
    """
    Iterates over the 1-neighbors of a base configuration c1 except those that only differs by the keys in `ignore`
    (default: ["heuristics", "h2"]). Essentially, these are hyperparameters that do not make sense to tune.
    Yields tuples: the second configuration c2, and the name of the different configuration.
    """
    for _,c2 in configurations.iterrows():

        if c2["algorithm"] in args.algorithms2:

            diff = (c1 != c2)
            if diff.sum() != 1:
                continue

            key = c1.index[diff][0]
            if key in ignore:
                continue

            yield c2, key


def different_key(c1, c2):
    different_keys = c1.index[(c1 != c2)]
    assert len(different_keys) == 1
    return different_keys[0]

def fontsize(labels):
    if len(labels) <= 5:
        return "medium"
    elif len(labels) <= 7:
        return "small"
    elif len(labels) <= 9:
        return "x-small"
    else:
        return "xx-small"


def plot_scatter1(df,p):
    """
    Make a scatter plot for each pair of configurations whose configuration edit distance is 1.
    Each point is given a different color depending on the domain.
    """

    plot_root = ensure_directory_pathname(args.root)

    df = df.fillna(float("inf")) # filling NaN with inf, because NaN != NaN confuses the edit distance
    configurations = df[["algorithm",*planning_option_names]].drop_duplicates()

    domains = df["domain"].unique()
    domains = sorted(domains)

    avg, std = compute_log_statistics(df)

    dirname=f"{args.prefix}-scatter1-{args.metric}"
    os.makedirs(os.path.join(plot_root, "tmp.plots", dirname),exist_ok=True)
    os.makedirs(os.path.join(plot_root, dirname),exist_ok=True)
    lazy_results = []
    for c1 in bases(configurations):
        for c2, key in neighbors(configurations, c1):
            if (key != "algorithm") or \
               (key == "algorithm" and set(args.algorithms1) == set(args.algorithms2)): # NxN matrix
                if c1[key] > c2[key]:
                    continue
            name1 = '-'.join(map(str,c1.sort_index().values))
            name2 = '-'.join(map(str,c2.sort_index().values))
            out = os.path.join(plot_root, "tmp.plots", dirname, f"{name1}__{name2}.pdf")
            if os.path.exists(out) and not args.force:
                continue
            print("[generating]", out)
            lazy_results.append(p.apply_async(plot_scatter1_sub, (domains, avg, std, c1, c2, out, args)))

    print("generating plots")
    wait_all_results(lazy_results)

    lazy_results = []
    for c1 in bases(configurations):
        name1 = '-'.join(map(str,c1.sort_index().values))
        lazy_results.append(
            p.apply_async(subprocess.run,
                          (["pdfunite",
                            *sorted(glob.glob(os.path.join(plot_root, "tmp.plots", dirname, f"{name1}__*.pdf"))),
                            os.path.join(plot_root, dirname, f"{name1}.pdf")], ),
                          {"stdout":subprocess.DEVNULL,
                           "stderr":subprocess.DEVNULL,}))

    print("combining plots")
    wait_all_results(lazy_results)

def plot_scatter1_sub(domains,avg,std,c1:pd.Series,c2:pd.Series,out,args):
    avg1 = pd.merge(left  = avg, right = pd.DataFrame([c1]))
    avg2 = pd.merge(left  = avg, right = pd.DataFrame([c2]))
    std1 = pd.merge(left  = std, right = pd.DataFrame([c1]))
    std2 = pd.merge(left  = std, right = pd.DataFrame([c2]))

    args.max_value = max([ finite_max(args,x[["metric"]].to_numpy()) for x in [avg1, avg2] ])
    args.min_value = min([ finite_min(args,x[["metric"]].to_numpy()) for x in [avg1, avg2] ])

    key = different_key(c1, c2)

    merged = pd.merge(left  = avg1,
                      right = avg2,
                      on=["domain","problem"])
    total = len(merged)
    c1_smaller = (merged.metric_x < merged.metric_y).sum()
    c2_smaller = (merged.metric_x > merged.metric_y).sum()

    fig, ax = plt.subplots(figsize=(3.6,3.6))
    for i, domain in enumerate(domains):
        avg_merged = pd.merge(left  = avg1[avg1.domain == domain],
                              right = avg2[avg2.domain == domain],
                              on="problem")
        std_merged = pd.merge(left  = std1[std1.domain == domain],
                              right = std2[std2.domain == domain],
                              on="problem")
        markers, caps, bars = \
            plt.errorbar(avg_merged.metric_x,
                         avg_merged.metric_y,
                         xerr=(avg_merged.metric_x * (1 - 1 / std_merged.metric_x),
                               avg_merged.metric_x * (std_merged.metric_x-1),),
                         yerr=(avg_merged.metric_y * (1 - 1 / std_merged.metric_y),
                               avg_merged.metric_y * (std_merged.metric_y-1),),
                         fmt=["o","s"][i // 20],
                         markersize=plt.rcParams['lines.markersize'] / 2,
                         markerfacecolor=[None, "white"][(i%20)//10],
                         linewidth=0.1,
                         label=translate(domain))
        for bar,cap in zip(bars,caps):
            bar.set_alpha(0.5)
            cap.set_alpha(0.5)

    plt.plot([args.min_value,args.max_value], [args.min_value,args.max_value])
    plt.xscale("log")
    plt.yscale("log")
    ax.set_xlim(args.min_value,args.max_value)
    ax.set_ylim(args.min_value,args.max_value)
    ax.set_xlabel(f"x: {args.metric}, {translate(key)}={translate(c1[key])}")
    ax.set_ylabel(f"y: {args.metric}, {translate(key)}={translate(c2[key])}")

    plt.tight_layout()
    plt.savefig(out,bbox_inches="tight")

    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(add_to_name(out,"-legend"),bbox_inches="tight")

    ax.get_legend().remove()

    # ax.arrow(x=10, dx=10, y=10, dy=-10)
    if args.maximizing:
        plt.annotate(f"{translate(key)}={translate(c2[key])} is better\n ({c1_smaller}/{total})",
                     xy=(0.1,0.9),xycoords='axes fraction',
                     xytext=(0.1,0.9),textcoords='axes fraction')
        plt.annotate(f"{translate(key)}={translate(c1[key])} is better\n ({c2_smaller}/{total})",
                     xy=(0.3,0.1),xycoords='axes fraction',
                     xytext=(0.3,0.1),textcoords='axes fraction')
    else:
        plt.annotate(f"{translate(key)}={translate(c1[key])} is better\n ({c1_smaller}/{total})",
                     xy=(0.1,0.9),xycoords='axes fraction',
                     xytext=(0.1,0.9),textcoords='axes fraction')
        plt.annotate(f"{translate(key)}={translate(c2[key])} is better\n ({c2_smaller}/{total})",
                     xy=(0.3,0.1),xycoords='axes fraction',
                     xytext=(0.3,0.1),textcoords='axes fraction')

    plt.tight_layout()
    plt.savefig(add_to_name(out,"-annotate"),bbox_inches="tight")


    plt.close()
    pass


def plot_scatter2(df,p):
    """
    For each key in the configuration,
    make a scatter plot comparing configurations that only differ in the value of that key.
    Points have the same color for all domains.
    For each base configuration, it plots all comparisons in one plot,
    e.g., when base=[A,B], comparison=[C,D], it produces 2 plots: A vs C+D, and B vs C+D
    """

    plot_root = ensure_directory_pathname(args.root)

    df = df.fillna(float("inf")) # filling NaN with inf, because NaN != NaN confuses the edit distance
    configurations = df[["algorithm",*planning_option_names]].drop_duplicates()

    domains = df["domain"].unique()
    domains = sorted(domains)

    avg, std = compute_log_statistics(df)

    dirname=f"{args.prefix}-scatter2-{args.metric}"
    os.makedirs(os.path.join(plot_root, "tmp.plots", dirname),exist_ok=True)
    os.makedirs(os.path.join(plot_root, dirname),exist_ok=True)
    lazy_results = []
    for c1 in bases(configurations):
        c2s = defaultdict(list)
        for c2, key in neighbors(configurations, c1):
            c2s[key].append(c2)

        for key, c2s_per_config in c2s.items():
            name1 = '-'.join(map(str,c1.sort_index().values))
            out = os.path.join(plot_root, "tmp.plots", dirname, f"{name1}__{key}.pdf")
            if os.path.exists(out) and not args.force:
                continue
            print("[generating]", out)
            lazy_results.append(p.apply_async(plot_scatter2_sub, (domains, avg, std, c1, key, c2s_per_config, out, args)))

    print("generating plots")
    wait_all_results(lazy_results)
    lazy_results = []
    for c1 in bases(configurations):
        name1 = '-'.join(map(str,c1.sort_index().values))
        lazy_results.append(
            p.apply_async(subprocess.run,
                          (["pdfunite",
                            *sorted(glob.glob(os.path.join(plot_root, "tmp.plots", dirname, f"{name1}__*.pdf"))),
                            os.path.join(plot_root, dirname, f"{name1}.pdf")], ),
                          {"stdout":subprocess.DEVNULL,
                           "stderr":subprocess.DEVNULL,}))

    print("combining plots")
    wait_all_results(lazy_results)

def plot_scatter2_sub(domains,avg,std,c1:pd.Series,key:str,c2s:list,out,args):
    avgs = [pd.merge(left  = avg, right = pd.DataFrame([c1]))] + \
           [pd.merge(left  = avg, right = pd.DataFrame([c2])) for c2 in c2s]
    stds = [pd.merge(left  = std, right = pd.DataFrame([c1]))] + \
           [pd.merge(left  = std, right = pd.DataFrame([c2])) for c2 in c2s]

    args.max_value = max([ finite_max(args,x[["metric"]].to_numpy()) for x in avgs ])
    args.min_value = min([ finite_min(args,x[["metric"]].to_numpy()) for x in avgs ])

    fig, ax = plt.subplots(figsize=(3,3))

    avg1 = avgs[0]
    std1 = stds[0]

    for i, c2, avg2, std2 in zip(range(len(c2s)), c2s, avgs[1:], stds[1:]):
        avg_merged = pd.merge(left  = avg1,
                              right = avg2,
                              on=["domain","problem"])
        std_merged = pd.merge(left  = std1,
                              right = std2,
                              on=["domain","problem"])
        markers, caps, bars = \
            plt.errorbar(avg_merged.metric_x,
                         avg_merged.metric_y,
                         xerr=(avg_merged.metric_x * (1 - 1 / std_merged.metric_x),
                               avg_merged.metric_x * (std_merged.metric_x-1),),
                         yerr=(avg_merged.metric_y * (1 - 1 / std_merged.metric_y),
                               avg_merged.metric_y * (std_merged.metric_y-1),),
                         fmt=["o","s"][i // 20],
                         markersize=plt.rcParams['lines.markersize'] * 0.5,
                         markerfacecolor="None",
                         markeredgewidth=0.7,
                         alpha=0.7,
                         elinewidth=0.1,
                         label=f"vs. {translate(c2[key])}")
        for bar,cap in zip(bars,caps):
            bar.set_alpha(0.5)
            cap.set_alpha(0.5)

    plt.plot([args.min_value,args.max_value], [args.min_value,args.max_value])
    plt.xscale("log")
    plt.yscale("log")
    ax.set_xlim(args.min_value,args.max_value)
    ax.set_ylim(args.min_value,args.max_value)
    ax.set_xlabel(f"x: {args.metric}, {translate(key)}={translate(c1[key])}")
    ax.set_ylabel(f"y: {args.metric}, others")

    plt.tight_layout()
    plt.savefig(out,bbox_inches="tight")

    plt.legend(ncol=1)
    plt.tight_layout()
    plt.savefig(add_to_name(out,"-legend"),bbox_inches="tight")

    if args.maximizing:
        plt.annotate(f"others are better",
                     xy=(0.1,0.9),xycoords='axes fraction',
                     xytext=(0.1,0.9),textcoords='axes fraction')
        plt.annotate(f"{translate(key)}={translate(c1[key])} is better",
                     xy=(0.3,0.1),xycoords='axes fraction',
                     xytext=(0.3,0.1),textcoords='axes fraction')
    else:
        plt.annotate(f"{translate(key)}={translate(c1[key])} is better",
                     xy=(0.1,0.9),xycoords='axes fraction',
                     xytext=(0.1,0.9),textcoords='axes fraction')
        plt.annotate(f"others are better",
                     xy=(0.3,0.1),xycoords='axes fraction',
                     xytext=(0.3,0.1),textcoords='axes fraction')
    plt.tight_layout()
    plt.savefig(add_to_name(out,"-annotate"),bbox_inches="tight")

    plt.close()
    pass


def plot_scatter3(df,p):
    """
    Make a scatter plot for one base configuration vs. all of its 1-neighbors
    whose edit distance from the base is 1.
    Points have the same color for all domains.
    For each base configuration, it plots all comparisons in one plot,
    e.g., when base=[A,B], comparison=[C,D], it produces 2 plots: A vs C+D, and B vs C+D
    """

    plot_root = ensure_directory_pathname(args.root)

    df = df.fillna(float("inf")) # filling NaN with inf, because NaN != NaN confuses the edit distance
    configurations = df[["algorithm",*planning_option_names]].drop_duplicates()

    domains = df["domain"].unique()
    domains = sorted(domains)

    avg, std = compute_log_statistics(df)

    dirname=f"{args.prefix}-scatter3-{args.metric}"
    os.makedirs(os.path.join(plot_root, "tmp.plots", dirname),exist_ok=True)
    os.makedirs(os.path.join(plot_root, dirname),exist_ok=True)
    lazy_results = []
    for c1 in bases(configurations):
        c2s = []
        for c2, _ in neighbors(configurations, c1):
            c2s.append(c2)

        name1 = '-'.join(map(str,c1.sort_index().values))
        out = os.path.join(plot_root, "tmp.plots", dirname, f"{name1}-all.pdf")
        if os.path.exists(out) and not args.force:
            continue
        print("[generating]", out)
        lazy_results.append(p.apply_async(plot_scatter3_sub, (domains, avg, std, c1, c2s, out, args)))

    print("generating plots")
    wait_all_results(lazy_results)
    lazy_results = []
    for c1 in bases(configurations):
        name1 = '-'.join(map(str,c1.sort_index().values))
        lazy_results.append(
            p.apply_async(subprocess.run,
                          (["pdfunite",
                            *sorted(glob.glob(os.path.join(plot_root, "tmp.plots", dirname, f"{name1}-all*.pdf"))),
                            os.path.join(plot_root, dirname, f"{name1}.pdf")], ),
                          {"stdout":subprocess.DEVNULL,
                           "stderr":subprocess.DEVNULL,}))

    print("combining plots")
    wait_all_results(lazy_results)

def plot_scatter3_sub(domains,avg,std,c1:pd.Series,c2s:list,out,args):
    if len(c2s) == 0:
        return
    avgs = [pd.merge(left  = avg, right = pd.DataFrame([c1]))] + \
           [pd.merge(left  = avg, right = pd.DataFrame([c2])) for c2 in c2s]
    stds = [pd.merge(left  = std, right = pd.DataFrame([c1]))] + \
           [pd.merge(left  = std, right = pd.DataFrame([c2])) for c2 in c2s]

    args.max_value = max([ finite_max(args,x[["metric"]].to_numpy()) for x in avgs ])
    args.min_value = min([ finite_min(args,x[["metric"]].to_numpy()) for x in avgs ])

    fig, ax = plt.subplots(figsize=(3,3))

    avg1 = avgs[0]
    std1 = stds[0]

    for i, c2, avg2, std2 in zip(range(len(c2s)), c2s, avgs[1:], stds[1:]):
        key = different_key(c1, c2)
        avg_merged = pd.merge(left  = avg1,
                              right = avg2,
                              on=["domain","problem"])
        std_merged = pd.merge(left  = std1,
                              right = std2,
                              on=["domain","problem"])
        markers, caps, bars = \
            plt.errorbar(avg_merged.metric_x,
                         avg_merged.metric_y,
                         xerr=(avg_merged.metric_x * (1 - 1 / std_merged.metric_x),
                               avg_merged.metric_x * (std_merged.metric_x-1),),
                         yerr=(avg_merged.metric_y * (1 - 1 / std_merged.metric_y),
                               avg_merged.metric_y * (std_merged.metric_y-1),),
                         fmt=["o","s"][i // 20],
                         markersize=plt.rcParams['lines.markersize'] * 0.5,
                         markerfacecolor="None",
                         markeredgewidth=0.7,
                         alpha=0.7,
                         elinewidth=0.1,
                         label=f"vs. {translate(key)}={translate(c2[key])}")
        for bar,cap in zip(bars,caps):
            bar.set_alpha(0.5)
            cap.set_alpha(0.5)

    plt.plot([args.min_value,args.max_value], [args.min_value,args.max_value])
    plt.xscale("log")
    plt.yscale("log")
    ax.set_xlim(args.min_value,args.max_value)
    ax.set_ylim(args.min_value,args.max_value)
    ax.set_xlabel(f"x: {args.metric}, base")
    ax.set_ylabel(f"y: {args.metric}, others")

    plt.tight_layout()
    plt.savefig(out,bbox_inches="tight")

    plt.legend(ncol=1)
    plt.tight_layout()
    plt.savefig(add_to_name(out,"-legend"),bbox_inches="tight")

    if args.maximizing:
        plt.annotate(f"others are better",
                     xy=(0.1,0.9),xycoords='axes fraction',
                     xytext=(0.1,0.9),textcoords='axes fraction')
        plt.annotate(f"base is better",
                     xy=(0.3,0.1),xycoords='axes fraction',
                     xytext=(0.3,0.1),textcoords='axes fraction')
    else:
        plt.annotate(f"base is better",
                     xy=(0.1,0.9),xycoords='axes fraction',
                     xytext=(0.1,0.9),textcoords='axes fraction')
        plt.annotate(f"others are better",
                     xy=(0.3,0.1),xycoords='axes fraction',
                     xytext=(0.3,0.1),textcoords='axes fraction')
    plt.tight_layout()
    plt.savefig(add_to_name(out,"-annotate"),bbox_inches="tight")

    plt.close()
    pass


def plot_hist2(df,p):
    """
    For each configuration X and for each key,
    it makes a histogram plot comparing 1-neighbor configurations of X,
    i.e., Y that differs from X in the value of the key.
    Each key has a separate plot.
    """

    plot_root = ensure_directory_pathname(args.root)

    df = df.fillna(float("inf")) # filling NaN with inf, because NaN != NaN confuses the edit distance
    configurations = df[["algorithm",*planning_option_names]].drop_duplicates()

    domains = df["domain"].unique()
    domains = sorted(domains)

    dirname=f"{args.prefix}-hist2-{args.metric}-{args.limit_rss}"
    os.makedirs(os.path.join(plot_root, "tmp.plots", dirname),exist_ok=True)
    os.makedirs(os.path.join(plot_root, dirname),exist_ok=True)
    lazy_results = []
    for c1 in bases(configurations):
        c2s = defaultdict(list)
        for c2, key in neighbors(configurations, c1):
            c2s[key].append(c2)

        for key, c2s_per_config in c2s.items():
            name1 = '-'.join(map(str,c1.sort_index().values))
            out = os.path.join(plot_root, "tmp.plots", dirname, f"{name1}__{key}.pdf")
            if os.path.exists(out) and not args.force:
                continue
            print("[generating]", out)
            lazy_results.append(p.apply_async(plot_hist_sub, (domains, df, c1, c2s_per_config, out, args)))

    print("generating plots")
    wait_all_results(lazy_results)
    lazy_results = []
    for c1 in bases(configurations):
        name1 = '-'.join(map(str,c1.sort_index().values))
        lazy_results.append(
            p.apply_async(subprocess.run,
                          (["pdfunite",
                            *sorted(glob.glob(os.path.join(plot_root, "tmp.plots", dirname, f"{name1}__*.pdf"))),
                            os.path.join(plot_root, dirname, f"{name1}.pdf")], ),
                          {"stdout":subprocess.DEVNULL,
                           "stderr":subprocess.DEVNULL,}))

    print("combining plots")
    wait_all_results(lazy_results)

def plot_hist3(df,p):
    """
    For each configuration X,
    it makes a histogram plot comparing all 1-neighbor configurations of X,
    i.e., Y that differs from X in the value of only one key.
    """

    plot_root = ensure_directory_pathname(args.root)

    df = df.fillna(float("inf")) # filling NaN with inf, because NaN != NaN confuses the edit distance
    configurations = df[["algorithm",*planning_option_names]].drop_duplicates()

    domains = df["domain"].unique()
    domains = sorted(domains)

    dirname=f"{args.prefix}-hist3-{args.metric}-{args.limit_rss}"
    os.makedirs(os.path.join(plot_root, "tmp.plots", dirname),exist_ok=True)
    os.makedirs(os.path.join(plot_root, dirname),exist_ok=True)
    lazy_results = []
    for c1 in bases(configurations):
        c2s = []
        for c2, key in neighbors(configurations, c1):
            c2s.append(c2)

        name1 = '-'.join(map(str,c1.sort_index().values))
        out = os.path.join(plot_root, "tmp.plots", dirname, f"{name1}.pdf")
        if os.path.exists(out) and not args.force:
            continue
        print("[generating]", out)
        lazy_results.append(p.apply_async(plot_hist_sub, (domains, df, c1, c2s, out, args)))
        # plot_hist_sub(domains, df, c1, c2s, out, args, true)

    print("generating plots")
    wait_all_results(lazy_results)
    lazy_results = []
    for c1 in bases(configurations):
        name1 = '-'.join(map(str,c1.sort_index().values))
        lazy_results.append(
            p.apply_async(subprocess.run,
                          (["pdfunite",
                            *sorted(glob.glob(os.path.join(plot_root, "tmp.plots", dirname, f"{name1}*.pdf"))),
                            os.path.join(plot_root, dirname, f"{name1}.pdf")], ),
                          {"stdout":subprocess.DEVNULL,
                           "stderr":subprocess.DEVNULL,}))

    print("combining plots")
    wait_all_results(lazy_results)


def plot_hist_sub(domains,df,c1:pd.Series,c2s:list,out,args):

    dfs = [pd.merge(left  = df, right = pd.DataFrame([c1]))] + \
          [pd.merge(left  = df, right = pd.DataFrame([c2])) for c2 in c2s]
    configs = [c1]+c2s

    def label(c1, c2):
        if c2 is c1:
            return translate(c2["algorithm"])+" (ours)"
        else:
            key = different_key(c1, c2)
            if key == "algorithm":
                return translate(c2[key])
            else:
                return f"{translate(key)}={translate(c2[key])}"


    zipped = [ (c, df) for c, df in zip(configs, dfs) ]
    zipped = sorted(zipped, key=lambda t: (order(t[0]["algorithm"]), label(c1,t[0])) )

    args.max_value = max([ finite_max(args,x[["metric"]].to_numpy()) for x in dfs ])
    args.min_value = min([ finite_min(args,x[["metric"]].to_numpy()) for x in dfs ])

    if args.xscale == "log":
        bins = np.logspace(np.log10(1e-8),np.log10(args.max_value), 1000)
    else:
        bins = np.linspace(0, args.max_value, 1000)

    fig, ax = plt.subplots(figsize=(6,3))

    for i, (c2, df) in enumerate(zipped):

        ys = []
        for j, seed in enumerate([23959, 30294, 30492, 4441, 26288]):
            df2 = df[df["seed"] == seed]
            if len(df2) == 0:
                continue
            counts, edges = np.histogram(df2[["metric"]], bins=bins)
            x, y = edges[:-1], counts.cumsum()
            y_interp = np.interp(bins, x, y)
            ys.append(y_interp)
        if len(ys) == 0:
            continue

        ys = np.vstack(ys)
        ymax = np.max(ys, axis=0)
        ymin = np.min(ys, axis=0)
        ymed = np.median(ys, axis=0)
        yavg = np.mean(ys, axis=0)

        ax.plot(bins, yavg,
                color=f"C{i}",
                # alpha=0.4,
                label=label(c1,c2),
                # label=None,
                linewidth=(1.2 if c2 is c1 else 0.6),
                linestyle=("solid" if i<10 else ("dashed" if i<20 else ("dashdot" if i<30 else "dotted"))))
        # to fill two lines, make a polygon by concatenating line1 and the inverted line2
        ax.fill(np.concatenate((bins, bins[::-1])),
                np.concatenate((ymax, ymin[::-1])),
                color=f"C{i}",
                alpha=0.2,
                label=None,
                linewidth=0,
                # linestyle=("solid" if i<10 else ("dashed" if i<20 else ("dashdot" if i<30 else "dotted")))
                )

    ymin, ymax = ax.set_ylim(auto=True)
    ax.set_ylim((100, (1+ymax//50)*50 ))
    ax.set_xlim(args.min, args.max)
    ax.set_xscale(args.xscale)
    ax.set_xlabel(f"x: {args.metric}")
    ax.set_ylabel(f"y: #solved")
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()


    if args.metric == "elapsed" and args.xscale == "log":
        plt.axvline(x=300, color='black', linestyle='--', linewidth=1)
        plt.text(280, 0, "x = 300", color='black', ha='right', va='bottom')
        plt.text(1800, 0, "x = 1800", color='black', ha='right', va='bottom')

    plt.tight_layout()
    plt.savefig(out,bbox_inches="tight")

    # https://stackoverflow.com/questions/47490586/change-the-legend-format-of-python-histogram
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    new_handles = [Line2D([], [],
                          ls=h.get_linestyle(),
                          lw=max(0.7,h.get_linewidth()),
                          c=h.get_markeredgecolor(),
                          ) for h in handles]

    plt.legend(handles=new_handles, labels=labels, fontsize="small",
               ncol=3,
               loc=('upper left' if args.xscale == "log" else 'lower right'))
    plt.tight_layout()
    plt.savefig(add_to_name(out,"-legend"),bbox_inches="tight")

    ax.set_title("\n".join(wrap("ours="+json.dumps(c1.to_dict(), sort_keys=True), 150)), fontsize="xx-small")
    plt.tight_layout()
    plt.savefig(add_to_name(out,"-title"),bbox_inches="tight")

    plt.close()




maximization_metrics = {
    "eval_sec",
    "exp_sec",
    "gen_sec",
}


if __name__ == "__main__":
    try:
        print(f"running with {len(os.sched_getaffinity(0))} processes")
        with mp.Pool(len(os.sched_getaffinity(0))) as p:
            df = load_files(p, args)
            if args.singleseed:
                df = df[df["seed"] == 23959]
            for metric,_min,_max in zip(args.metrics,args.mins,args.maxs):
                if metric.endswith("_rss"):
                    args.metric = metric[:-4]
                    args.limit_rss = True
                else:
                    args.metric = metric
                    args.limit_rss = False

                args.maximizing = metric in maximization_metrics
                args.min = _min
                args.max = _max
                if "scatter1" in args.modes:
                    plot_scatter1(cleanup(df),p)
                if "scatter2" in args.modes:
                    plot_scatter2(cleanup(df),p)
                if "scatter3" in args.modes:
                    plot_scatter3(cleanup(df),p)
                if "histogram2" in args.modes:
                    plot_hist2(cleanup(df),p)
                if "histogram3" in args.modes:
                    plot_hist3(cleanup(df),p)
    except:
        fattrace.format()

