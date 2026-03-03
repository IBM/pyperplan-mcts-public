#!/bin/bash

# When load == true (default), regenerate the parquet file containing the entire pandas table.
# When force == true, regenerate all plots.

export load=${1:-true}
shift 1
export force=${1:-false}
shift 1

root=downward-benchmarks
# root=__testdomains              # for test

if $load
then
    ./count_planning.py \
        /dev/null \
        --root $root \
        --disable-cache
fi

./count_planning.py \
    result.csv \
    --metrics evaluations \
    --maxs 10000 \
    --root $root


if $force
then
    options=" --force "
else
    options=""
fi

# ECAI2024 scale-invariant

# histogram: compare gbfs and other mcts vs normal2
./plot_planning.py \
    --algorithms2 \
    gbfs \
    UCT \
    UCTStar \
    NormalizedUCT \
    NormalizedUCTStar \
    UCTV \
    \
    UCTNormal \
    UCTNormalStar \
    UCTNormal2Star \
    \
    TTTTNormal \
    TTTTNormalStar \
    \
    --algorithms1 \
    UCTNormal2 \
    --metrics expansions evaluations elapsed \
    --mins 1 1 1 1 \
    --maxs 4000 10000 300 \
    \
    --modes histogram2 \
    --prefix ecai2024 \
    --root $root \
    $options

# histogram: compare different hyperparameters of finite-bound bandits
parallel -j 1 --line-buffer ./plot_planning.py \
    --algorithms1 {} \
    --metrics expansions evaluations elapsed \
    --mins 1 1 1 1 \
    --maxs 4000 10000 300 \
    \
    --modes histogram2 \
    --prefix ecai2024 \
    --root $root \
    $options \
    ::: \
    UCT \
    UCTStar \
    NormalizedUCT \
    NormalizedUCTStar \
    UCTV \


# scatter: compare gbfs vs normal2
./plot_planning.py \
    --algorithms2 \
    gbfs \
    --algorithms1 \
    UCTNormal2 \
    \
    --metrics evaluations solution_length \
    --mins 1 1 \
    --maxs 10000 10000 \
    \
    --modes scatter1 \
    --prefix ecai2024 \
    --root $root \
    $options

# scatter: compare gbfs and finite-bound mcts, also compare hyperparameter (exploration coefficient)
./plot_planning.py \
    --algorithms1 \
    gbfs \
    UCT \
    UCTStar \
    NormalizedUCT \
    NormalizedUCTStar \
    UCTV \
    --metrics evaluations \
    --mins 1  \
    --maxs 10000 \
    \
    --modes scatter3 \
    --prefix ecai2024 \
    --root $root \
    $options


# AAAI2026 extreme

# compare gbfs and other mcts vs uniform
./plot_planning.py \
    --algorithms2 \
    gbfs \
    softmin \
    UCT \
    UCTStar \
    UCTNormal \
    UCTNormalStar \
    UCTNormal2 \
    UCTNormal2Star \
    \
    CHKUniform \
    UCTNormal2Plus \
    \
    MaxSearch ThresholdAscent RobustUCT \
    \
    --algorithms1 \
    UCTUniform \
    \
    --metrics expansions evaluations elapsed \
    --mins 1 1 1 1 \
    --maxs 4000 10000 300 \
    \
    --modes histogram2 \
    --prefix aaai2026 \
    --root $root \
    $options

# compare strong algorithms1
./plot_planning.py \
    --algorithms1 \
    gbfs \
    UCTNormal2 \
    UCTNormal2Plus \
    UCTUniform \
    \
    --metrics evaluations solution_length \
    --mins 1 1 \
    --maxs 10000 10000 \
    \
    --modes scatter1 \
    --prefix aaai2026 \
    --root $root \
    $options

