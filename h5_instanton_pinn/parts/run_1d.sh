#!/bin/bash
cd /home/stoch/Desktop/PINNS/h5_instanton_pinn/
H5_CASES=digital_K50 H5_EXTRA_REPS=4 /usr/bin/time -v timeout 300 /home/stoch/Desktop/PINNS/.venv/bin/python verify_1d_wkb.py > log_1d_c.txt 2>&1
H5_CASES=put_K50 /usr/bin/time -v timeout 300 /home/stoch/Desktop/PINNS/.venv/bin/python verify_1d_wkb.py > log_1d_d.txt 2>&1
echo DONE > parts/run_1d.done
