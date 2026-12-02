from torch.utils.tensorboard import SummaryWriter
# SummaryWriter comes from torch.utils.tensorboard; it is a class provided by PyTorch
# used to record various data during training (loss, accuracy, images, model structure, parameter distributions, etc.) into log files,
# which can later be opened in the TensorBoard visualization tool, helping us intuitively monitor and debug the training process
# For specific usage see the official docs: https://docs.pytorch.org/docs/2.13/tensorboard.html

# Create the writer and specify the log directory
# (data will be written to the directory later, making it easy to monitor and visualize the process)
writer = SummaryWriter(log_dir = './logs')
# When log_dir is not specified, a directory like runs/current_time_hostname is created by default

# Record scalar data (the most common usage, e.g. how loss and accuracy change with training steps, such as epochs)
for step in range(100):
    # Write scalar data into the directory for monitoring
    # add_scalar: record 1 scalar to 1 chart
    # Parameter explanation: tag is like the name of a chart, scalar_value is like the y value, global_step is like the x value
    writer.add_scalar(tag = 'scaler / y=x', scalar_value = step, global_step = step)
    writer.add_scalar(tag = 'scaler / y=x^2', scalar_value = step**2, global_step = step)

# Since this is an IO operation, remember to close it to make sure all data is written to disk
writer.close()

# Then start the service and open the browser to view the charts
# terminal command:
# Start the tensorboard service: tensorboard --logdir input_method_rnn/test/logs
