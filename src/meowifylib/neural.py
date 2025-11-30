import math
import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryPrecision, BinaryRecall, BinaryF1Score, BinaryAveragePrecision

from meowifylib.eval import MirEvalMetric


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: Logits, targets: Binary (0 or 1)
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)

        # 2. Apply the full focal loss equation
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        """
        Calculates the Dice Loss (1 - Dice Coefficient).
        Smooth is added to prevent division by zero.
        """
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        # 1. Apply Sigmoid to logits to get probabilities [0, 1]
        # This is critical if your model output (inputs) are raw logits.
        inputs = torch.sigmoid(inputs)

        # 2. Flatten the tensors to compute global intersection and union
        # Inputs and targets should be (B, C, H, W). We flatten to (B*C*H*W)
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        # 3. Calculate Intersection (True Positives) and Union
        intersection = (inputs * targets).sum()
        union = inputs.sum() + targets.sum()

        # 4. Compute Dice Coefficient
        dice_coefficient = (2. * intersection + self.smooth) / (
                union + self.smooth)

        # 5. Dice Loss is 1 - Dice Coefficient
        return 1 - dice_coefficient


# Define the Combined Loss
class CombinedLoss(nn.Module):
    def __init__(self, lambda_dice=1.0, focal_alpha=0.25, focal_gamma=2):
        super().__init__()

        # Weighting factor for the Dice component
        self.lambda_dice = lambda_dice

        # Initialize the two component losses
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma,
                                    reduction='mean')
        self.dice_loss = DiceLoss(smooth=1e-6)

    def forward(self, inputs, targets):
        # 1. Calculate Focal Loss (Classification focus)
        focal = self.focal_loss(inputs, targets)

        # 2. Calculate Dice Loss (Structural overlap focus)
        dice = self.dice_loss(inputs, targets)

        # 3. Combine with a weighted sum
        total_loss = focal + self.lambda_dice * dice

        return total_loss

class ViT2MidiNet(L.LightningModule):
    def __init__(self, lr=0.0001, warmup_epochs=5, epochs=20):
        super().__init__()
        self.save_hyperparameters()  # Saves lr, epochs, etc to checkpoints

        self.lr = lr
        self.warmup_epochs = warmup_epochs
        self.epochs = epochs

        # --- Architecture: Encoder ---
        # We use 128x512 internally (padded), but actual input is 120x512
        self.encoder = timm.create_model(
            'vit_tiny_patch16_224',
            pretrained=True,
            num_classes=0,
            img_size=(128, 512),  # Padded size
            dynamic_img_size=True
        )

        # Adapt input to 1 channel (CQT) instead of 3 (RGB)
        old_weights = self.encoder.patch_embed.proj.weight
        self.encoder.patch_embed.proj.weight = nn.Parameter(
            old_weights.mean(dim=1, keepdim=True))

        embed_dim = self.encoder.num_features  # 768

        # --- Architecture: Decoder ---
        # Upsample from bottleneck (8x32) back to full size (128x512)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 256, kernel_size=2, stride=2),
            # -> 16x64
            nn.BatchNorm2d(256), nn.GELU(),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),  # -> 32x128
            nn.BatchNorm2d(128), nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),  # -> 64x256
            nn.BatchNorm2d(64), nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),  # -> 128x512
            nn.BatchNorm2d(32), nn.GELU(),
        )

        # --- Architecture: Head ---
        # Compress 120 frequency bins (2 per note) into 60 notes
        self.final_proj = nn.Conv2d(32, 1, kernel_size=(2, 1), stride=(2, 1))

        # --- Loss ---
        self.loss_fn = CombinedLoss(focal_alpha=0.25, focal_gamma=2, lambda_dice=1.0)

        # --- Metrics (GPU accelerated) ---
        self.train_metrics = MetricCollection({
            "f1": BinaryF1Score(),
        }, prefix="train_")
        self.val_metrics = MetricCollection({
            "map": BinaryAveragePrecision(),
            "mireval": MirEvalMetric(),
            "f1": BinaryF1Score(),
            "precision": BinaryPrecision(),
            "recall": BinaryRecall(),
        }, prefix="val_")

    def forward(self, x):
        """
        x: input tensor (batch, 1, 120, 512)
        """
        # 1. Pad Height: 120 -> 128 (to be divisible by patch size 16)
        # F.pad order: (left, right, top, bottom)
        x_padded = F.pad(x, (0, 0, 4, 4), "constant", 0)

        # 2. Encode
        features = self.encoder.forward_features(x_padded)

        # Remove CLS token
        if self.encoder.num_prefix_tokens > 0:
            features = features[:, self.encoder.num_prefix_tokens:]

        # 3. Reshape: (B, Seq, Dim) -> (B, Dim, H, W)
        # Grid size for 128x512 input with patch 16 is 8x32
        B, N, C = features.shape
        features = features.transpose(1, 2).reshape(B, C, 8, 32)

        # 4. Decode (Upsample) -> (B, 32, 128, 512)
        decoded = self.decoder(features)

        # 5. Crop Padding: 128 -> 120
        # We added 4 to top and 4 to bottom
        decoded = decoded[:, :, 4:-4, :]

        # 6. Project: Compress 2 bins per note -> 1 note
        # Input: (B, 32, 120, 512) -> Output: (B, 1, 60, 512)
        logits = self.final_proj(decoded)

        return logits

    def training_step(self, batch, batch_idx):
        stft, target_midi = batch

        # Ensure correct shapes: STFT needs channel dim
        if stft.dim() == 3: stft = stft.unsqueeze(1)  # (B, 1, 120, T)
        if target_midi.dim() == 3: target_midi = target_midi.unsqueeze(1)

        logits = self.forward(stft)

        # Loss
        loss = self.loss_fn.forward(logits, target_midi)

        # Logging
        batch_value = self.train_metrics(torch.sigmoid(logits), target_midi.int())
        self.log_dict(
            batch_value, on_step=True, on_epoch=False, prog_bar=True
        )
        self.log("lr", self.lr_schedulers().get_last_lr()[-1], on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)

        return loss

    def on_train_epoch_end(self) -> None:
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        stft, target_midi = batch

        if stft.dim() == 3: stft = stft.unsqueeze(1)
        if target_midi.dim() == 3: target_midi = target_midi.unsqueeze(1)

        logits = self.forward(stft)
        loss = self.loss_fn.forward(logits, target_midi)

        # Probabilities for metrics
        preds = torch.sigmoid(logits)
        target_int = target_midi.int()

        # Update Metrics
        self.val_metrics.update(preds, target_int)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        self.log_dict(
            self.val_metrics.compute(),
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )
        self.val_metrics.reset()


    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)

        # Cosine annealing with warmup (Copied from your reference)
        def lr_lambda(epoch):
            if epoch < self.warmup_epochs:
                return float(epoch) / float(max(1, self.warmup_epochs))
            return max(
                0.01,
                0.5 * (1.0 + math.cos(math.pi * (epoch - self.warmup_epochs) / (
                        self.epochs - self.warmup_epochs)))
            )

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }

    def predict_step(self, batch, batch_idx):
        if isinstance(batch, list):
            stft, target_midi = batch

            if stft.dim() == 3: stft = stft.unsqueeze(1)
            if target_midi.dim() == 3: target_midi = target_midi.unsqueeze(1)
            return torch.sigmoid(self.forward(stft)).squeeze(1), target_midi.squeeze(1)
        else:
            stft = batch
            if stft.dim() == 3: stft = stft.unsqueeze(1)
            return torch.sigmoid(self.forward(stft)).squeeze(1)