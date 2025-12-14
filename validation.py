import torch
import torch.nn as nn
import numpy as np



class CustomModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(CustomModel, self).__init__()
        self.linear_1 = nn.Linear(19, 64)
        self.linear_2 = nn.Linear(64, 32)
        self.output_3 = nn.Linear(32, 2)
    def forward(self, x):
        input_0 = x[:, 0:19]
        linear_1_out = self.linear_1(input_0)
        linear_1_out = torch.relu(linear_1_out)
        linear_2_out = self.linear_2(linear_1_out)
        linear_2_out = torch.relu(linear_2_out)
        output_3_out = self.output_3(linear_2_out)
        output_3_out = torch.softmax(output_3_out, dim=1)
        return output_3_out
