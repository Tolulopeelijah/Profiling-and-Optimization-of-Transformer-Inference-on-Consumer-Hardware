import argparse

parser = argparse.ArgumentParser()

profile = parser.add_subparsers(title = "profile" required=True, help='profile a transformer model for a cleaner report ')
profile.add_argument("--m", "-model_path", dest="model_path")
profile.add_argument("--hf", "-hugging_face_link", dest="hf_link")
profile.add_argument("--i", "-input", dest="input_")




optimize = parser.add_subparsers(title = "optim" required=True, help='profile across optims combo and recomend best combo')

profile.add_argument("--m", "-model_path", dest="model_path")
profile.add_argument("--hf", "-hugging_face_link", dest="hf_link")
profile.add_argument("--i", "-input", dest="input_")
profile.add_argument("--hf", "-hugging_face_link", dest="hf_link")
optimize.add_argument("--f", "-flash_attention", dest="input_")
optimize.add_argument("--kv", "-kv_cache", dest="input_")
optimize.add_argument("--q", "-quantization", dest="input_")
optimize.add_argument("--tc", "-torch.compile", dest="input_")
optimize.add_argument("--ex", "-exhaustive?", dest="input_")













parser.add_argument('-model_path', '--m')
parser.add_argument('-input', '--i')

model_path = parser.parse_args().m
input_ = parser.parse_args().i