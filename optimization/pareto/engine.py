from itertools import combinations 
from profiler import profile

def stra_combo(selected, strategies):

    trying_stra = list(filter(lambda x: x.__name__ in selected, strategies))
    strategy_bucket = combinations(trying_stra)
    return strategy_bucket



def profiler(strategy_bucket, model_source, input_text, model_path_arg, input_arg):
    profiles = {}
    for strategy in strategy_bucket:
        _, profile_result = profile(model_source, input_text, model_path_arg, input_arg)
        profiles[strategy] = profile_result
    
    return profiles


def pareto_optimals(profiles):
    ...

    return optimals, profiles[*optimals]

