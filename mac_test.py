import torch
import sys

print(sys.executable)
print(torch.__version__)
print(torch.backends.mps.is_available())