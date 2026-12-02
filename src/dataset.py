# This file loads the data and converts it into a Dataloader for training

import torch
from torch.utils.data import Dataset, DataLoader
# Learning notes:
# Dataset (defines how to fetch a single sample)
#    ↓
# TensorDataset is a "ready-made implementation" of Dataset (specifically for pure tensor data)
#    ↓
# DataLoader (wraps the Dataset; handles batching, shuffling and parallel loading)
import pandas as pd
import config

# 1. Define the Dataset
class InputMethodDataset(Dataset):
    def __init__(self, path):
        # Read the data, format is orient = 'records', lines=True; the data type is currently pandas.DataFrame, converted to a list of dicts for convenience later
        # For details on how to_dict() converts shapes, see: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_dict.html)
        self.data = pd.read_json(path, orient = 'records', lines=True).to_dict(orient = 'records')

    def __len__(self):
        # This function returns the total length of the dataset
        return len(self.data)

    def __getitem__(self, index):
        # This function returns one sample (in tensor format) by index
        input_tensor = torch.tensor(self.data[index]['input'], dtype = torch.long)
        target_tensor = torch.tensor(self.data[index]['target'], dtype = torch.long)
        return input_tensor, target_tensor


# 2. Provide a method for getting the dataloader
def get_dataloader(train=True):
    path = config.PROCESSED_DATA_DIR / ('train.jsonl' if train else 'test.jsonl')
    dataset = InputMethodDataset(path)
    return DataLoader(dataset, batch_size = config.BATCH_SIZE, shuffle = True)

if __name__ == '__main__':
    train_dataloader = get_dataloader()
    test_dataloader = get_dataloader(train = False)
    print(len(train_dataloader))    # See how many batches of training samples there are
    print(len(test_dataloader)) # See how many batches of test samples there are

    for input_tensor, target_tensor in train_dataloader:
        print(input_tensor.shape)   # input_tensor.shape: [batch_size, seq_len]
        print(target_tensor.shape)  # output_tensor.shape: [batch_size]
        break
