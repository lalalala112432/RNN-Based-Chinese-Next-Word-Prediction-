# This file defines the model (the core uses an RNN)

from torch import nn
import config

class InputMethodModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Start building the modules (layers) this model needs
        self.embedding = nn.Embedding(num_embeddings = vocab_size, embedding_dim = config.EMBEDDING_DIM) # Use randomly initialized word vectors (future optimization: pretrained word vectors can also be used via from_pretrained)
        self.rnn = nn.RNN(input_size = config.EMBEDDING_DIM, hidden_size = config.HIDDEN_SIZE, batch_first = True)  # Use an RNN; num_layers and bidirectional use their default values
        self.linear =  nn.Linear(in_features = config.HIDDEN_SIZE, out_features = vocab_size)   # Linear layer


    def forward(self, x):
        # Define the order of the forward pass

        # x.shape: [batch_size, seq_len]
        # First, convert tokens into word vectors
        embed = self.embedding(x)

        # embed.shape: [batch_size, seq_len, embedding_dim]
        # Next, feed the word vectors to the rnn for training
        output, _ = self.rnn(embed)

        # output.shape: [batch_size, seq_len, num_direction * hidden_size]
        # Since this is an input method prediction problem, only the state of the last token is used for prediction (the state of the last token already contains the preceding context and the token itself)
        last_hidden_state = output[:, -1, :]

        # last_hidden_state: [batch_size, num_direction * hidden_size]
        output = self.linear(last_hidden_state)

        # output.shape: [batch_size, vocab_size]
        return output

