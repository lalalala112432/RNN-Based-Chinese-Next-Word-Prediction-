# Put all related configurations in this file (e.g. file paths, hyperparameters, etc.) for unified management

from pathlib import Path  # Use the Path class to handle file paths
# Path parameter settings:
# __file__: the absolute path of the current file
# Create a Path object
# .parent: the parent directory of the current Path object (Path(__file__).parent --> src; Path(__file__).parent.parent --> input_method_rnn)
# / : the Path object overrides the '/' operator, which can be used to join paths
ROOT_DIR = Path(__file__).parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
LOGS_DIR = ROOT_DIR / "logs"
MODELS_DIR = ROOT_DIR / "models"

# Token length of the input data x
SEQ_LEN = 5

# Number of samples per training batch
BATCH_SIZE = 64

# Vector dimension of each token
EMBEDDING_DIM = 128

# RNN layer hyperparameters
# Generally hidden_size should be larger than input_size, because hidden_size represents the mapping of the preceding context + the current token (input); the more dimensions, the more information it can hold
HIDDEN_SIZE = 256

# Training hyperparameters
# Learning rate
LEARNING_RATE = 1e-3
# Number of training epochs
EPOCHS = 10
