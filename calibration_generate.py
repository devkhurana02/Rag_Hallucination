"""Use the pilot's generation code and checkpoints in a separate output tree."""
import sys
from pathlib import Path
import verbosity_generate as gen
from stream_mistral import loader

if __name__ == '__main__':
    gen.ROOT = Path('data/calibration400')
    name = sys.argv[1]
    gen.main(name, loader if name == 'mistral' else None)
