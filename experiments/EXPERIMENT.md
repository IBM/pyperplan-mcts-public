
# Usage

## Running

Run `experiments.sh` to generate a list of commands to run.
This script enumerates the list of commands that contain all necessary configurations
(random seed x algorithm x heuristics x ... x domain x problem.)
and writes them to the standard output, one command per line.

Read this output and submit it to your favorite job scheduler of your choice,
or run them directly using tools like GNU parallel.

Example: Running it on your computer, running 4 commands in parallel

    ./experiments.sh | parallel -j 4 --bar

Example: Submit all commands to a Slurm job scheduler

    ./experiments.sh | parallel sbatch --cpus-per-task=1 --mem=2G --time=00:30:00 --wrap="{}"

Example: Submit all commands to a PBS/Torque job scheduler

    ./experiments.sh | parallel qsub -l nodes=1:ppn=1 -l walltime=02:00:00 {}

Example: Submit all commands to a LSF job scheduler

    ./experiments.sh | parallel bsub -n 4 -W 00:30 {}

Example: Submit all commands to a Sun Grid Engine job scheduler

    ./experiments.sh | parallel qsub -cwd -V -b y {}

*Disclaimer: My experience is limited to only some of the schedulers above. Examples are from chatgpt; Do not trust them!*

The script is idempotent, i.e.,
if the result file (a JSON file containing the search statisics, generated plan, etc.) of a command already exists,
then it skips the corresponding command, rather than overwriting an existing file.
In other words, once all experiments finished, running `experiments.sh` again should not print anything.


## Reporting

To generate tables and plots, run `report.sh`.

For a faster processing,
it first loads all json files in `downward-benchmarks/` containing the search statistics
and caches the result to `downward-benchmarks/df.parquet`.
Then the subsequent scripts load this file to generate tables, plots, etc.

Tables are written in a csv file.
You can load this file in a spreadsheet application with a pivot table feature, mainly Libreoffice Calc.
