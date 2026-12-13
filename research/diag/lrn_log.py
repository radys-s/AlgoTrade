import sys, pickle
from pathlib import Path
from research.run import load_strategy_class, with_params, simulation_config
from simulator.simulator import ExchangeSimulator
data, out = sys.argv[1], sys.argv[2]
cls = with_params(load_strategy_class('strategies/exp_r3_learn.py'), {'lrn_log': 1})
s = cls()
sim = ExchangeSimulator(strategy=s, config=simulation_config(None))
r = sim.run(Path(data))
pickle.dump((s.lrn_rows, s.lrn_mids, r.pnl), open(out, 'wb'))
print(data, r.pnl, len(s.lrn_rows), len(s.lrn_mids))
