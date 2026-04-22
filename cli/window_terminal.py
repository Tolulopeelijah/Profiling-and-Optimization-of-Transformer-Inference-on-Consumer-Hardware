import argparse

parser = argparse.ArgumentParser()

parser.add_argument('-model_path', '--m')
parser.add_argument('-input', '--i')

model_path = parser.parse_args().m
input_ = parser.parse_args().i