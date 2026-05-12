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

def dominate(pi, pj, directions=['max', 'max', 'max', 'min']):

    at_least_one_better = False
    
    for i, j, direction in zip(pi, pj, directions):
        if direction == 'max': # Larger is better
            if i > j:
                at_least_one_better = True
            elif i < j:
                return False
        else:  # Smaller is better 
            if i < j:
                at_least_one_better = True
            elif i > j:
                return False
    
    return at_least_one_better

def pareto_optimals(profiles: list[list], directions: list = None):
    """Returns Pareto optimal profiles with customizable optimization directions"""
    if not profiles:
        return []

    if directions is None:
        directions = ['max'] * len(profiles[0])
    
    dominated = [False for _ in profiles]
    
    for i in range(len(profiles)):
        if not dominated[i]:
            for j in range(len(profiles)):
                if i != j and dominate(profiles[j], profiles[i], directions):
                    dominated[i] = True
                    break
    
    return [profiles[i] for i in range(len(profiles)) if not dominated[i]]