# This file evaluates the model

import torch
import config
from model import InputMethodModel
from dataset import get_dataloader
from predict import predict_batch
from tqdm import tqdm
from tokenizer import JiebaTokenizer


def evaluate(model, test_dataloader, device):
    # This function implements the evaluation logic

    # Initialize the metrics
    top1_acc_count = 0
    top5_acc_count = 0
    total_count = 0

    # Loop over every batch of the test set for evaluation
    for inputs, targets in tqdm(test_dataloader, desc='Testing progress'):
        inputs = inputs.to(device)
        # inputs.shape: [batch_size, seq_len]
        targets = targets.tolist()
        # targets.shape: [batch_size], e.g. [1, 3, 5]


        # Forward pass (predict one sample)
        top5_indexes_list = predict_batch(model, inputs)
        # top5_indexes_list.shape: [batch_size, 5], e.g. [[1, 3, 5, 7, 8], [2, 4, 6, 8, 10], [7, 2, 9, 10, 5]]

        # Compute the metrics
        for target, top5_indexes in zip(targets, top5_indexes_list):
            total_count += 1
            if target == top5_indexes[0]:
                top1_acc_count += 1
            if target in top5_indexes:
                top5_acc_count += 1

    return top1_acc_count / total_count, top5_acc_count / total_count


def run_evaluate():
    # Prepare resources for prediction
    # Note: resources used for prediction must not be placed inside predict, otherwise they would be reloaded for every prediction (e.g. loading the vocabulary and model every time)
    #   1. Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #   2. Vocabulary
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / 'vocab.txt')
    print('Vocab loaded successfully')

    #   3. Model
    model = InputMethodModel(vocab_size = tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'best.pt', map_location = device))  # map_location: load the weights onto the current device, so a model saved on GPU can also be loaded on a CPU-only machine
    print('Model loaded successfully')

    #   4. Evaluation dataset
    test_dataloader = get_dataloader(train=False)

    #   5. Evaluation logic
    top1_acc, top5_acc = evaluate(model,test_dataloader, device)
    print('Evaluation results')
    print(f'top1_acc: {top1_acc}')
    print(f'top5_acc: {top5_acc}')



if __name__ =='__main__':
    run_evaluate()
