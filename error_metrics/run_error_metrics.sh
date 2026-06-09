#!/bin/bash

#SBATCH --time=10:00
#SBATCH --account=digital_human_jobs


module load cuda/11.8

python error_metrics.py
