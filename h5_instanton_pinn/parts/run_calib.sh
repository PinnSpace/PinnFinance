#!/bin/bash
cd /home/stoch/Desktop/PINNS/h5_instanton_pinn/
P=/home/stoch/Desktop/PINNS/.venv/bin/python
timeout 170 $P benchmark_5d_10d_tails.py calib --dim 5 --payoff basket --scan 0.50 0.55 > parts/log_calib_5b2.txt 2>&1 &
timeout 170 $P benchmark_5d_10d_tails.py calib --dim 5 --payoff worst --scan 0.30 0.36 > parts/log_calib_5w2.txt 2>&1 &
wait
timeout 170 $P benchmark_5d_10d_tails.py calib --dim 10 --payoff basket --scan 0.50 0.56 > parts/log_calib_10b.txt 2>&1 &
timeout 170 $P benchmark_5d_10d_tails.py calib --dim 10 --payoff worst --scan 0.30 0.36 > parts/log_calib_10w.txt 2>&1 &
wait
echo DONE > parts/run_calib.done
