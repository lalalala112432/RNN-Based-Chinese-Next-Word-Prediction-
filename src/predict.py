# This file uses the trained model to make predictions
import torch
import config
from model import InputMethodModel
import jieba
from tokenizer import JiebaTokenizer

def predict_batch(model, inputs):
    """
    This function predicts one sample, so it can be reused for both prediction and model evaluation
    :param model: model
    :param inputs: input (shape: [batch_size, seq_len])
    :return: prediction result (shape: [batch_size, 5])
    """
    model.eval()
    with torch.no_grad():  # context_manager: disable gradient computation during testing, to prevent excessive gradient accumulation (inside this code block, PyTorch's autograd tracking is temporarily turned off -- regardless of whether a tensor's requires_grad was originally True or False, no operation inside this block builds a computation graph or records grad_fn, and the results automatically have requires_grad=False) (benefits: the testing phase does not need gradients at all, computing them would waste GPU memory and compute; not recording the computation graph greatly reduces GPU memory usage)
        output = model(inputs)
        # output.shape: [batch_size, vocab_size]
    # Next, convert the predictions into words (first find the token ids with the top 5 probabilities, then convert them into words)
    # For details on topk(), see: https://docs.pytorch.org/docs/main/generated/torch.topk.html
    top5_indexes = torch.topk(output,k = 5).indices  # Get the token ids with the top 5 probabilities in output (it returns a value list and a corresponding index list; the token ids correspond to the index list and the probabilities to the value list), take the index list
    # top5_indexes.shape: [batch_size, 5]

    # top5_indexes is a tensor type; convert it to a list for convenience
    top5_indexes_list = top5_indexes.tolist()
    return top5_indexes_list



def predict(text, model, tokenizer: JiebaTokenizer, device):
    # This function: takes text as input and returns the top 5 predicted tokens

    #   1. Process the input
    # Required input format: [batch_size, seq_len]
    # First, tokenize
    indexes = tokenizer.encode(text)
    input_tensor = torch.tensor([indexes], dtype = torch.long)  # Note: the extra [] keeps the input 2-dimensional: [1, seq_len]
    # Since the model uses a fixed device, remember to put the data on the same fixed device
    input_tensor = input_tensor.to(device)

    # 2. Prediction logic
    # First, run the forward pass to get the predictions
    top5_indexes_list = predict_batch(model, input_tensor)
    # Convert token ids back to text
    # Since usually only one text is passed in, batch_size is usually 1, so just use list[0] to get the sample for convenience instead of iterating
    top5_tokens = [tokenizer.index2word[index] for index in top5_indexes_list[0]]

    return top5_tokens

def run_predict():
    # An interface that takes user input and produces output (makes predictions)
    # This interface records the history of user input for prediction, rather than predicting from the current input only

    # Prepare resources for prediction
    # Note: resources used for prediction must not be placed inside predict, otherwise they would be reloaded for every prediction (e.g. loading the vocabulary and model every time)
    #   1. Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #   2. Vocabulary
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / 'vocab.txt')
    print('Vocab loaded successfully')

    #   3. Model
    model = InputMethodModel(vocab_size = tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR/'best.pt', map_location = device))  # map_location: load the weights onto the current device, so a model saved on GPU can also be loaded on a CPU-only machine
    print('Model loaded successfully')



    # Start predicting
    print('Welcome to the input method model (enter q or quit to exit) ')
    input_history = ''  # This variable records the user's input history
    while True:
        user_input = input("> ")
        if user_input in ['q', 'quit']:
            print('See you next time!')
            break
        if user_input.strip() == '':
            print('Please enter some text')
            continue
        input_history += user_input
        print(f'Input history: {input_history}')
        top5_tokens = predict(input_history, model, tokenizer, device)
        print(f'Prediction results: {top5_tokens}')





if __name__ == '__main__':
    run_predict()
