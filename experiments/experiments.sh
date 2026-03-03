#!/bin/bash -e

root=downward-benchmarks
# root=__testdomains              # for test

# deterministic configurations
det (){
    parallel -j 4 ./generate_commands.py --root $root \
             ::: --seed \
             ::: 23959 \
             ::: planning \
             ::: --evaluation-limit \
             ::: 10000 \
             ::: --search-time-limit \
             ::: 300 \
             $@
}

# non-deterministic configurations with random seeds
nondet (){
    parallel -j 4 ./generate_commands.py --root $root \
             ::: --seed \
             ::: 23959 30294 30492 4441 26288 \
             ::: planning \
             ::: --evaluation-limit \
             ::: 10000 \
             ::: --search-time-limit \
             ::: 300 \
             $@
}


uct (){
    nondet ::: --heuristics \
           ::: hff hadd hmax gc lff hffpo lffpo \
           ::: --exploration-coefficient \
           ::: 1.0 0.5 \
           ::: --algorithms \
           ::: \
           UCT UCTStar NormalizedUCT NormalizedUCTStar UCTV
}

uct-more-coefficients (){
    nondet ::: --heuristics \
           ::: hff hadd hmax gc lff hffpo lffpo \
           ::: --exploration-coefficient \
           ::: 0.1 0.3 3.0 \
           ::: --algorithms \
           ::: \
           UCT
}

normal (){
    nondet ::: --heuristics \
           ::: hff hadd hmax gc lff hffpo lffpo \
           ::: --algorithms \
           ::: \
           UCTNormal \
           UCTNormalStar \
           UCTNormal2 \
           UCTNormal2Star
}

extreme (){
    nondet ::: --heuristics \
           ::: hff hadd hmax gc lff hffpo lffpo \
           ::: --algorithms \
           ::: \
           UCTNormal2Plus \
           UCTUniform \
           CHKUniform
}

tttt (){
    nondet ::: --heuristics \
           ::: hff hadd hmax gc lff hffpo lffpo \
           ::: --algorithms \
           ::: \
           TTTTNormal{,Star}
}

maxbandit (){
    nondet ::: --heuristics \
           ::: hff hadd hmax gc lff hffpo lffpo \
           ::: --algorithms \
           ::: \
           MaxSearch ThresholdAscent RobustUCT
}

baselines (){
    # no preferred op
    det ::: --heuristics \
        ::: hff hadd hmax gc lff \
        ::: --algorithms \
        ::: \
        gbfs gbfs2
}

cpp-baselines (){
    det ::: --heuristics \
        ::: hff hadd hmax gc lff hffpo lffpo \
        ::: --algorithms \
        ::: \
        gbfs3 wastar5
}

cpp-softmin (){
    nondet ::: --heuristics \
           ::: hff hadd hmax gc lff hffpo lffpo \
           ::: --algorithms \
           ::: \
           softmin
}


uct
# uct-more-coefficients
normal
extreme
tttt
maxbandit
baselines
# cpp-baselines
# cpp-softmin


