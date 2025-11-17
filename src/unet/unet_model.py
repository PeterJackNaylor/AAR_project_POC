import torch
import torch.nn as nn


def load_model(key, device):
    if key == 'unet':
        resnet = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_resnet50', pretrained=True)
        # Modify first conv layer to accept 3 channels (already 3 in our case, but clarify)
        resnet.classifier[4] = nn.Conv2d(
            in_channels=256,   # 3 PCs
            out_channels=2,
            kernel_size=1,
            stride=1,
            bias=False
        )
        resnet = resnet.to(device)
        return resnet
    else:
        raise ValueError(f"Model key '{key}' not recognized.")
