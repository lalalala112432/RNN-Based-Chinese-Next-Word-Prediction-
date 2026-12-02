# This file trains the model
import time

import torch
from dataset import get_dataloader
from model import InputMethodModel
import config
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from tokenizer import JiebaTokenizer


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    """
    This function trains one epoch
    :param model: model
    :param dataloader: dataset
    :param loss_fn: loss function
    :param optimizer: optimizer
    :param device: device
    :return: average loss of the current epoch
    """
    # Set the model to training mode
    model.train()

    # Use a variable to record the loss
    total_loss = 0

    # Iterate over every batch in one epoch
    for inputs, targets in tqdm(dataloader, desc='Training'):
        inputs = inputs.to(device)
        targets = targets.to(device)

        # inputs.shape: [batch_size, seq_len]
        # targets.shape: [batch_size]

        # Forward pass
        outputs = model(inputs)
        # outputs.shape: [batch_size, vocab_size]
        loss = loss_fn(outputs, targets)

        # Backward pass & update gradients
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def train():
    #   1. Determine the device used for training
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #   2. Load the training dataset
    dataloader = get_dataloader(train=True)

    #   3. Load the vocabulary (to be passed into the model as a parameter later)
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / 'vocab.txt')

    #   4. Load the model
    model = InputMethodModel(vocab_size = tokenizer.vocab_size).to(device)

    #   5. Define the loss function
    loss_fn = torch.nn.CrossEntropyLoss()

    #   6. Define the optimizer (using Adam)
    optimizer = torch.optim.Adam(model.parameters(), lr = config.LEARNING_RATE)

    #   7. Define the tensorboard writer (used to monitor loss changes)
    # Append the current time as the directory name, and keep writing to the same tag later, so that different runs are recorded in the same chart
    # Start the tensorboard service: tensorboard --logdir input_method_rnn/logs
    writer = SummaryWriter(log_dir = config.LOGS_DIR/time.strftime("%Y-%m-%d_%H-%M-%S"))

    #   8. Start training
    best_loss = float('inf')        # This variable stores the smallest loss, used to decide whether to save the model; the initial value is the maximum (float infinite)
    for epoch in range(config.EPOCHS):
        print('='*10, f'Epoch: {epoch+1}', '='* 10)
        # Logic for training one epoch
        # Record the loss change after each epoch
        loss = train_one_epoch(model, dataloader, loss_fn, optimizer, device)
        print(f'loss: {loss}')

        # Write to the directory with the tensorboard service, to record loss changes
        # Note: to watch the loss change in real time, remember to start the tensorflow service first, then start training
        writer.add_scalar(tag = 'loss', scalar_value = loss, global_step = epoch)

        # Save the model
        if loss < best_loss:
            best_loss = loss
            # state_dict() exports all learnable parameters (and buffers) inside the model or optimizer as an ordered dictionary (OrderedDict)
            # pt, or pth: a special pytorch format
            torch.save(model.state_dict(), config.MODELS_DIR/'best.pt')
            print('Current best model saved successfully')

    writer.close()

if __name__ == '__main__':
    train()
