import argparse
from profiler import profile
from optimization import optimize 


parser = argparse.ArgumentParser()
subparser = parser.add_subparsers(title = "profile", required=False, help='profile a transformer model for a cleaner report ')


profile = subparser.add_parser(name = "profile", help='profile a transformer model for a cleaner report ')
profile.add_argument("-m", "--model_path", dest="model_path")
profile.add_argument("-l", "--hugging_face_link", dest="hf_link")
profile.add_argument("-i", "--input", dest="input_")




optimize = subparser.add_parser(name = "optimize", help='profile across optims combo and recomend best combo')

optimize.add_argument("-m", "--model_path", dest="model_path")
optimize.add_argument("-l", "--hugging_face_link", dest="hf_link")
optimize.add_argument("-i", "--input", dest="input_")
optimize.add_argument("-f", "--flash_attention", dest="input_")
optimize.add_argument("-k", "--kv_cache", dest="input_")
optimize.add_argument("-q", "--quantization", dest="input_")
optimize.add_argument("-t", "--torch.compile", dest="input_")
optimize.add_argument("-e", "--exhaustive?", dest="input_")




args = parser.parse_args()

if args.command == "profile":
    profile(args)
elif args.command == "optimize":
    optimize(args)