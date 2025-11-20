import torch
import torch.nn as nn
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights

def load_model(key, device, train_dataloader):

    nT, nC, nH, nW = train_dataloader.dataset.X_tensor.shape
    if key == 'unet':
        resnet = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_resnet50', weights=DeepLabV3_ResNet50_Weights.DEFAULT, pretrained=True)
        
        if nC != 3:
            original_conv1 = resnet.backbone.conv1
            new_conv1 = nn.Conv2d(
                in_channels=nC,
                out_channels=original_conv1.out_channels,
                kernel_size=original_conv1.kernel_size,
                stride=original_conv1.stride,
                padding=original_conv1.padding,
                bias=original_conv1.bias is not None
            )
            original_weights = original_conv1.weight.data
            new_weights = new_conv1.weight.data
            for i in range(0, nC, 3):
                if i + 3 <= nC:
                    new_weights[:, i:i+3, :, :] = original_weights[:, :, :, :]
                else:
                    r = nC - i
                    new_weights[:, i:, :, :] = original_weights[:, :r, :, :]
            new_conv1.weight.data = new_weights
            resnet.backbone.conv1 = new_conv1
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
