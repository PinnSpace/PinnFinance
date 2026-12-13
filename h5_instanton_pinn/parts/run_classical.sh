#!/bin/bash
cd /home/stoch/Desktop/PINNS/h5_instanton_pinn/
P=/home/stoch/Desktop/PINNS/.venv/bin/python
while pgrep -f "benchmark_5d_10d_tails.py calib" > /dev/null; do sleep 2; done
/usr/bin/time -f "%U user %e wall %M KB" timeout 200 $P benchmark_5d_10d_tails.py classical --dim 5 --payoff basket > parts/log_classical_5d_basket.txt 2>&1 &
/usr/bin/time -f "%U user %e wall %M KB" timeout 200 $P benchmark_5d_10d_tails.py classical --dim 5 --payoff worst > parts/log_classical_5d_worst.txt 2>&1 &
wait
/usr/bin/time -f "%U user %e wall %M KB" timeout 200 $P benchmark_5d_10d_tails.py classical --dim 10 --payoff basket > parts/log_classical_10d_basket.txt 2>&1 &
/usr/bin/time -f "%U user %e wall %M KB" timeout 200 $P benchmark_5d_10d_tails.py classical --dim 10 --payoff worst > parts/log_classical_10d_worst.txt 2>&1 &
wait
echo DONE > parts/run_classical.done
