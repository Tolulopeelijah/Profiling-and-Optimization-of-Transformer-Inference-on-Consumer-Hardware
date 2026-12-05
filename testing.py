# quick test in tests/pareto_test.py or directly
from optimization.pareto.engine import run_engine
fronts = run_engine(["flash_attention", "quantization"], "openaicommunity/gpt2", "hello world")
print(fronts)  # raw dict, not the formatted print
