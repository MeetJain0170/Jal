import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class UNet(nn.Module):
    """
    Transfer-Learning UNet using a ResNet34 backbone.
    Pass encoder_weights=None when loading a trained checkpoint to avoid
    unnecessary ImageNet downloads on cold start / offline environments.
    """
    def __init__(self, in_channels=3, out_channels=3, base=64, encoder_weights="imagenet"):
        super(UNet, self).__init__()
        # `base` kept for backward compatibility with older checkpoint loaders
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=out_channels,
            activation=None,
        )

    def forward(self, x):
        # Forward pass
        out = self.model(x)
        # Apply sigmoid to constraint output between 0 and 1
        out = torch.sigmoid(out)
        return out

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)