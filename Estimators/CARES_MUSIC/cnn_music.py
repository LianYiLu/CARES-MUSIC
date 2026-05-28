"""CNN-MUSIC estimator (regressor + separately-trained CNN source-count classifier).

Two regressor head modes are supported (selected by `head_mode`):

* 'legacy'  -- same head as TCN-MUSIC.  Trained with MinimalPermutationRMSPE,
   inferred with `estimation[:K]`.

* 'detr'    -- DETR-style set-prediction head with Hungarian matching loss
   (`utils.detr_doa_loss.DETRDoALoss`).  At inference we pick the K predictions
   with the highest learned presence scores -- not the first K.

In both modes the CLASSIFIER is the standalone CNNSourceCountModel (raw IQ ->
source count), trained independently by CNNSourceCountEstimator.
"""
import os
import sys
from datetime import datetime
from time import sleep, time

import numpy as np
import torch
import torch.nn.functional as tnf
from torch.utils.data import DataLoader
from tqdm import tqdm

from Estimators.CNN_MUSIC.cnn_music_classifier_model import (
    ConvolutionalNeuralNetworkMUSICClassifierModel,
)
from Estimators.CNN_MUSIC.cnn_music_model import ConvolutionalNeuralNetworkMUSICModel
from Estimators.CNN_SOURCE_COUNT.spectral_source_count_model import (
    CovarianceFusionSourceCountModel,
    EigenvalueSourceCountModel,
)
from Estimators.MUSIC_BASE.music_base import MUSICBaseEstimator
from Estimators.MUSIC_BASE.music_base import _clip_and_check_gradients
from Estimators.MUSIC_BASE.music_base import _require_finite_tensor
from Estimators.MUSIC_BASE.music_base import _save_state_dict_checkpoint
from utils.detr_doa_loss import DETRDoALoss
from utils.torch_dataset import TorchDataset
from utils.ask import ask


class ConvolutionalNeuralNetworkMUSIC(MUSICBaseEstimator):
    """CNN-MUSIC with a *separately trained* CNN source-count classifier
    and an optional DETR-style head for the regressor."""

    def __init__(
            self,
            *args,
            source_counts=tuple(range(1, 8)),
            head_mode="detr",
            feature_extractor="cnn",
            complex_resnet_depth="resnet18",
            complex_resnet_base_channels=16,
            complex_attention=True,
            complex_attention_reduction=8,
            presence_weight=1.0,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if head_mode not in ("legacy", "detr"):
            raise ValueError(f"head_mode must be 'legacy' or 'detr', got {head_mode!r}")
        self.source_counts = tuple(int(source_count) for source_count in source_counts)
        if not self.source_counts:
            raise ValueError("source_counts must contain at least one source count.")
        self.head_mode = head_mode
        self.feature_extractor = feature_extractor
        self.complex_resnet_depth = complex_resnet_depth
        self.complex_resnet_base_channels = complex_resnet_base_channels
        self.complex_attention = complex_attention
        self.complex_attention_reduction = complex_attention_reduction
        self.presence_weight = float(presence_weight)
        self.name = self.system_name()
        if head_mode == "detr":
            self.detr_loss = DETRDoALoss(
                number_of_slots=ConvolutionalNeuralNetworkMUSICModel.NUMBER_OF_SLOTS,
                presence_weight=presence_weight,
                device=self.device,
            )
        else:
            self.detr_loss = None

    # -------- model construction -------- #
    def initiate_the_regressor(self):
        return ConvolutionalNeuralNetworkMUSICModel(
            angle_grids=self.angle_grids,
            rx_ula=self.rx_ula,
            head_mode=self.head_mode,
            feature_extractor=self.feature_extractor,
            complex_resnet_depth=self.complex_resnet_depth,
            complex_resnet_base_channels=self.complex_resnet_base_channels,
            complex_attention=self.complex_attention,
            complex_attention_reduction=self.complex_attention_reduction,
            device=self.device,
        )

    def initiate_the_classifier(self):
        return ConvolutionalNeuralNetworkMUSICClassifierModel(
            number_of_ula_elements=self.number_of_ula_elements,
            number_of_classes=len(self.source_counts),
            device=self.device,
        )

    def system_name(self, name=None):
        suffix = getattr(self, "head_mode", "detr")
        default = "CNN-MUSIC" if suffix == "legacy" else "CNN-MUSIC-DETR"
        self.name = default if name is None else name
        return self.name

    # -------- training -------- #
    def train_regressor(
            self,
            training_data,
            training_targets,
            validation_data,
            validation_targets,
            learning_rate=0.001,
            betas=(0.9, 0.999),
            batch_size=64,
            number_of_epochs=200,
            model_path=None,
    ):
        """Train the regressor.

        In 'legacy' mode this delegates to `MUSICBaseEstimator.train_regressor`
        unchanged.  In 'detr' mode it runs a custom loop with DETRDoALoss.
        """
        if self.head_mode == "legacy":
            return super().train_regressor(
                training_data, training_targets, validation_data, validation_targets,
                learning_rate=learning_rate, betas=betas,
                batch_size=batch_size, number_of_epochs=number_of_epochs,
                model_path=model_path,
            )

        # ----- DETR-mode custom loop ----- #
        if model_path is not None and os.path.exists(model_path):
            if not ask("Model already exists in the path. Do you like to overwrite?"):
                sys.exit()

        print(f"[{self.name}] DETR-mode regressor training...\n")

        train_dataset = TorchDataset(training_data, training_targets)
        validation_dataset = TorchDataset(validation_data, validation_targets)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        model = self.initiate_the_regressor()
        trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate, betas=betas)

        training_loss_history = np.zeros(number_of_epochs, np.float32)
        validation_loss_history = np.zeros(number_of_epochs, np.float32)
        best_validation_loss = float("inf")
        best_epoch = 0
        start_time_of_training = time()
        print("Training started at:", datetime.now().strftime("%Y/%m/%d, %H:%M:%S"))
        sleep(0.1)
        for epoch in range(number_of_epochs):
            training_loss = 0.0
            validation_loss = 0.0

            model.train()
            for input_batch, target_batch in tqdm(train_loader):
                optimizer.zero_grad()
                input_batch = input_batch.to(self.device)
                target_batch = target_batch.to(self.device)
                angles, presence_logits, _ = model(input_batch)
                batch_loss = self.detr_loss.loss(angles, presence_logits, target_batch)
                _require_finite_tensor(batch_loss, f"DETR regressor training loss at epoch {epoch + 1}")
                batch_loss.backward()
                _clip_and_check_gradients(trainable_parameters, max_norm=1.0)
                optimizer.step()
                training_loss += batch_loss.item()
            training_loss /= len(train_loader)
            if not np.isfinite(training_loss):
                raise FloatingPointError(f"Non-finite DETR regressor training loss at epoch {epoch + 1}: {training_loss}")
            training_loss_history[epoch] = training_loss

            model.eval()
            with torch.no_grad():
                for input_batch, target_batch in validation_loader:
                    input_batch = input_batch.to(self.device)
                    target_batch = target_batch.to(self.device)
                    angles, presence_logits, _ = model(input_batch)
                    batch_loss = self.detr_loss.loss(angles, presence_logits, target_batch)
                    _require_finite_tensor(batch_loss, f"DETR regressor validation loss at epoch {epoch + 1}")
                    validation_loss += batch_loss.item()
            validation_loss /= len(validation_loader)
            if not np.isfinite(validation_loss):
                raise FloatingPointError(f"Non-finite DETR regressor validation loss at epoch {epoch + 1}: {validation_loss}")
            validation_loss_history[epoch] = validation_loss
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch + 1
                _save_state_dict_checkpoint(model, str(model_path) if model_path is not None else None)

            print(
                f"|epoch={epoch + 1:3d}/{number_of_epochs:3d}"
                f"|total_time={(time() - start_time_of_training) / 60:.2f}m"
                f"|training_loss={training_loss:.4f}"
                f"|validation_loss={validation_loss:.4f}|"
            )
            sleep(0.1)

        print("Training ended at:", datetime.now().strftime("%Y/%m/%d, %H:%M:%S"))
        if model_path is not None:
            print(
                f"Best finite DETR regressor checkpoint: epoch {best_epoch}, "
                f"validation_loss={best_validation_loss:.6f}, path={model_path}"
            )
        return training_loss_history, validation_loss_history

    def train_classifier(self, *args, **kwargs):
        """No-op: classifier is the separately trained CNNSourceCountModel."""
        print(
            f"[{self.name}] Classifier is the separately trained "
            f"CNNSourceCountModel; skipping internal classifier training."
        )
        empty = np.zeros(0, np.float32)
        return empty, empty, empty, empty

    # -------- loading -------- #
    def load_classifier_model(self, model_path):
        if not os.path.exists(model_path):
            print(f"There is no classifier model at: {model_path}")
            sys.exit()
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint and "architecture" in checkpoint:
            architecture = checkpoint["architecture"]
            self.source_counts = tuple(int(value) for value in checkpoint.get("source_counts", self.source_counts))
            model_kwargs = {
                "number_of_ula_elements": int(checkpoint.get("number_of_ula_elements", self.number_of_ula_elements)),
                "number_of_classes": len(self.source_counts),
                "hidden_units": int(checkpoint.get("hidden_units", 128)),
                "dropout": float(checkpoint.get("dropout", 0.2)),
                "device": self.device,
            }
            if architecture == "eigenvalue_mlp":
                self.classifier_model = EigenvalueSourceCountModel(**model_kwargs)
            elif architecture == "covariance_fusion":
                self.classifier_model = CovarianceFusionSourceCountModel(**model_kwargs)
            else:
                raise ValueError(f"Unsupported source-count classifier architecture: {architecture}")
            self.classifier_model.load_state_dict(checkpoint["state_dict"])
        else:
            self.classifier_model = self.initiate_the_classifier().to(self.device)
            self.classifier_model.load_state_dict(checkpoint)
        self.classifier_model.eval()

    # -------- inference -------- #
    def estimate(self, received_signal, number_of_sources=None):
        """Estimate DOAs for a single received signal.

        legacy mode -> first K of the regressor output
        detr mode   -> top-K predictions sorted by presence score
        """
        if self.regressor_model is None:
            print("Regressor model is not loaded. Load the model first.")
            sys.exit()

        with torch.no_grad():
            received_signal = torch.from_numpy(received_signal)
            received_signal = torch.cat(
                [received_signal.real.float(), received_signal.imag.float()]
            ).to(self.device)
            received_signal = received_signal.unsqueeze(dim=0).to(self.device)

            # K from the standalone CNN classifier (raw IQ -> K).
            if number_of_sources is None:
                if self.classifier_model is None:
                    print("Classifier model is not loaded. Load the classifier first.")
                    sys.exit()
                logits = self.classifier_model(received_signal)
                probabilities = tnf.softmax(logits, dim=1)
                predicted_index = int(torch.argmax(probabilities, dim=1).cpu().numpy()[0])
                number_of_sources = int(self.source_counts[predicted_index])

            if self.head_mode == "legacy":
                estimation, _ = self.regressor_model(received_signal)
                if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                    torch.cuda.synchronize()
                estimation = estimation.cpu().numpy()[0, :number_of_sources]
            else:
                # DETR: pick top-K predictions by presence score.
                angles, presence_logits, _ = self.regressor_model(received_signal)
                if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                    torch.cuda.synchronize()
                scores = torch.sigmoid(presence_logits[0])         # [7]
                k = min(number_of_sources, scores.shape[0])
                topk_idx = torch.topk(scores, k=k).indices         # [K]
                estimation = angles[0, topk_idx].cpu().numpy()
                estimation.sort()                                   # ascending for downstream matching

        return estimation, number_of_sources
