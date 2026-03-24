
# Pyperplan-MCTS

This repository is a fork of [Pyperplan](https://github.com/aibasel/pyperplan)
that contains python-based implementations of various Monte-Carlo Tree Search algorithms
evaluated in two papers:

* Stephen Wissow and Masataro Asai. "Scale-Adaptive Balancing of Exploration and
  Exploitation in Classical Planning." 27th European Conference on Artificial
  Intelligence. 2024. **Best paper award.**

* Masataro Asai and Stephen Wissow. "Extreme Value Monte Carlo Tree Search for
  Classical Planning." AAAI Conference on Artificial Intelligence. 2026.

A fast-downward based repository is going to be published separately.


# Setup

Install miniforge3 (open-source version of miniconda3) for environment isolation.
Follow https://github.com/conda-forge/miniforge?tab=readme-ov-file#requirements-and-installers .

Next, run

``` sh
git submodule update --init --recursive
conda env create -f environment.yml
conda activate pyperplan-mcts-public
```

to download the dependencies and activate the environment.

An archive containing the experimental results can be found in the [releases](releases) page.

# Experiments

See experiments/EXPERIMENT.md

# Citations

```
@inproceedings{asai2026extreme,
  title={Extreme Value Monte Carlo Tree Search for Classical Planning},
  author={Asai, Masataro and Wissow, Stephen},
  booktitle={AAAI Conference on Artificial Intelligence},
  year={2026}
}

@inproceedings{DBLP:conf/ecai/WissowA24,
  author       = {Stephen Wissow and
                  Masataro Asai},
  editor       = {Ulle Endriss and
                  Francisco S. Melo and
                  Kerstin Bach and
                  Alberto Jos{\'{e}} Bugar{\'{\i}}n Diz and
                  Jose Maria Alonso{-}Moral and
                  Sen{\'{e}}n Barro and
                  Fredrik Heintz},
  title        = {Scale-Adaptive Balancing of Exploration and Exploitation in Classical
                  Planning},
  booktitle    = {{ECAI} 2024 - 27th European Conference on Artificial Intelligence,
                  19-24 October 2024, Santiago de Compostela, Spain - Including 13th
                  Conference on Prestigious Applications of Intelligent Systems {(PAIS}
                  2024)},
  series       = {Frontiers in Artificial Intelligence and Applications},
  volume       = {392},
  pages        = {4216--4223},
  publisher    = {{IOS} Press},
  year         = {2024},
  url          = {https://doi.org/10.3233/FAIA240994},
  doi          = {10.3233/FAIA240994},
  timestamp    = {Mon, 03 Mar 2025 21:02:32 +0100},
  biburl       = {https://dblp.org/rec/conf/ecai/WissowA24.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```

# License

The source code follows the original license of pyperplan (the GNU General Public License 3, GPLv3).
