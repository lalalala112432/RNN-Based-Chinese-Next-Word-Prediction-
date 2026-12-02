# This file is only for learning & testing the RNN layer

import torch.nn as nn
import torch

# Create the RNN layer
# Parameters:
# input_size: the vector of each token
# hidden_size : number of output neurons of the hidden layer
# batch_first: whether the input data format is (batch, seq_len, vector) --> batch_first = True, or (seq_len, batch, vector) --> batch_first = False
# bidirectional: whether bidirectional is enabled
rnn = nn.RNN(input_size = 3, hidden_size = 4, batch_first = True, num_layers = 2, bidirectional = True)

# Since batch_first = True, the input shape must be (batch_size, seq_len, input_size)
input = torch.randn(2, 4, 3)

# The RNN starts the forward pass
# output.shape = (batch_size, seq_len, 2*hidden_size)
# hn.shape = (num_layers * num_direction, batch_size, hidden_size)
output, hn = rnn(input)

print(output.shape)
print(hn.shape)



