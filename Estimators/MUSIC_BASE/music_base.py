import sys
import os
import numpy as np
from utils.ask import ask
from utils.uniform_linear_array import UniformLinearArray
from tqdm import tqdm
import h5py
from utils.torch_dataset import TorchDataset
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as tnf
from Estimators.MUSIC_BASE.music_base_model import MUSICBaseModel
from Estimators.MUSIC_BASE.music_base_classifier_model import MUSICBaseClassifierModel
from time import time
from time import sleep
from datetime import datetime
from utils.minimal_permutation_rmspe import MinimalPermutationRMSPE
from utils.awgn import awgn


def _last_linear_output_size(state_dict, prefix):
    weight_keys = [
        key for key, value in state_dict.items()
        if key.startswith(prefix) and key.endswith(".weight") and value.ndim == 2
    ]
    if not weight_keys:
        return None
    last_weight_key = sorted(
        weight_keys,
        key=lambda key: int(key.split(".")[1]) if key.split(".")[1].isdigit() else -1,
    )[-1]
    return int(state_dict[last_weight_key].shape[0])


def _replace_sequential_output_layer(model, attribute_name, output_size, device):
    sequential = getattr(model, attribute_name)
    linear_indices = [
        index for index, layer in enumerate(sequential)
        if isinstance(layer, torch.nn.Linear)
    ]
    output_index = linear_indices[-1]
    output_layer = sequential[output_index]
    if output_layer.out_features != output_size:
        sequential[output_index] = torch.nn.Linear(
            output_layer.in_features,
            output_size,
        ).to(device)


def _require_finite_tensor(value, context):
    if not torch.isfinite(value).all().item():
        scalar = value.detach().flatten()[0].item() if value.numel() else float("nan")
        raise FloatingPointError(f"Non-finite {context}: {scalar}")


def _clip_and_check_gradients(parameters, max_norm=1.0):
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)
    if not torch.isfinite(grad_norm).all().item():
        raise FloatingPointError(f"Non-finite gradient norm after clipping: {grad_norm.item()}")
    return grad_norm


def _save_state_dict_checkpoint(model, model_path):
    if model_path is None:
        return
    parent = os.path.dirname(model_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(model.state_dict(), model_path)


class MUSICBaseEstimator:
    def __init__(self,
                 angle_grids=np.linspace(-np.pi/2, np.pi/2, 360, endpoint=False),
                 number_of_snapshots=200,
                 rx_ula=UniformLinearArray(8),
                 classifier_source_counts=(2, 3, 4, 5),
                 device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                 ):
        self.device = device
        self.angle_grids = angle_grids
        self.number_of_angles = angle_grids.shape[0]
        self.number_of_snapshots = number_of_snapshots
        self.rx_ula = rx_ula
        self.number_of_ula_elements = rx_ula.number_of_elements
        self.classifier_source_counts = tuple(int(value) for value in classifier_source_counts)
        self.regressor_model = None
        self.classifier_model = None
        rmspe = MinimalPermutationRMSPE(device=device)
        self.rmspe = rmspe.loss
        self.name = self.system_name()

    def system_name(self, name=None):
        if name is None:
            self.name = "MUSIC-Base"
        else:
            self.name = name
        return self.name

    def generate_data(
            self,
            receiver,
            number_of_samples_per_snr,
            snr_db: list,
            number_of_sources: list,
            data_path=None,
    ):
        if os.path.exists(data_path):
            if ask('Data exists in path. Use/Generate'):
                file = h5py.File(data_path, 'r')
                data = np.array(file.get('data'))
                targets = np.array(file.get('targets'))
                file.close()
                return data, targets

        data = np.zeros((number_of_samples_per_snr * len(snr_db),
                         2 * self.number_of_ula_elements,
                         self.number_of_snapshots), np.float32)
        targets = np.zeros((number_of_samples_per_snr * len(snr_db),
                            self.number_of_ula_elements), np.float32)

        with tqdm(total=number_of_samples_per_snr * len(snr_db)) as progressbar:
            for snr_index in range(len(snr_db)):
                for sample_index in range(number_of_samples_per_snr):
                    number_of_sources_in_this_iteration = number_of_sources[sample_index % len(number_of_sources)]
                    angles = np.random.uniform(low=self.angle_grids[0],
                                               high=self.angle_grids[-1],
                                               size=number_of_sources_in_this_iteration)
                    received_signal = \
                        receiver.receive(angles,
                                         number_of_sources_in_this_iteration)
                    snr_db_in_this_iteration = snr_db[snr_index]
                    noisy_received_signal = awgn(received_signal, snr_db_in_this_iteration, 0)
                    index = snr_index * number_of_samples_per_snr + sample_index
                    data[index, :self.number_of_ula_elements, :] = np.real(noisy_received_signal)
                    data[index, self.number_of_ula_elements:, :] = \
                        np.imag(noisy_received_signal)

                    targets[index, :] = \
                        np.pad(angles,
                               (0, self.number_of_ula_elements - number_of_sources_in_this_iteration),
                               'constant',
                               constant_values=np.pi)
                    progressbar.update()

        file = h5py.File(data_path, 'w')
        file.create_dataset('data', data=data)
        file.create_dataset('targets', data=targets)
        file.close()

        return data, targets

    def initiate_the_regressor(self):
        model = MUSICBaseModel(self.angle_grids, self.rx_ula, self.device)
        return model

    def initiate_the_classifier(self):
        model = MUSICBaseClassifierModel(
            self.regressor_model,
            number_of_classes=len(self.classifier_source_counts),
            device=self.device,
        )
        return model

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
        if model_path is not None and os.path.exists(model_path):
            if not ask('Model already exists in the path. Do you like to overwrite?'):
                sys.exit()

        print("regressor training...\n")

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
                estimations_batch, _ = model(input_batch)
                batch_loss = self.rmspe(estimations_batch, target_batch)
                _require_finite_tensor(batch_loss, f"regressor training loss at epoch {epoch + 1}")
                batch_loss.backward()
                _clip_and_check_gradients(trainable_parameters, max_norm=1.0)
                optimizer.step()
                training_loss += batch_loss.item()

            training_loss = training_loss / len(train_loader)
            if not np.isfinite(training_loss):
                raise FloatingPointError(f"Non-finite regressor training loss at epoch {epoch + 1}: {training_loss}")
            training_loss_history[epoch] = training_loss

            model.eval()
            for input_batch, target_batch in validation_loader:
                with torch.no_grad():
                    input_batch = input_batch.to(self.device)
                    target_batch = target_batch.to(self.device)
                    estimations_batch, _ = model(input_batch)
                    batch_loss = self.rmspe(estimations_batch, target_batch)
                    _require_finite_tensor(batch_loss, f"regressor validation loss at epoch {epoch + 1}")
                    validation_loss += batch_loss.item()

            validation_loss = validation_loss / len(validation_loader)
            if not np.isfinite(validation_loss):
                raise FloatingPointError(f"Non-finite regressor validation loss at epoch {epoch + 1}: {validation_loss}")
            validation_loss_history[epoch] = validation_loss
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch + 1
                _save_state_dict_checkpoint(model, model_path)

            print(f'|epoch={epoch + 1:3d}/{number_of_epochs:3d}'
                  f'|total_time={(time() - start_time_of_training) / 60:.2f}m'
                  f'|training_loss={training_loss:.4f}'
                  f'|validation_loss={validation_loss:.4f}|')
            sleep(0.1)

        print("Training ended at:", datetime.now().strftime("%Y/%m/%d, %H:%M:%S"))
        if model_path is not None:
            print(
                f"Best finite regressor checkpoint: epoch {best_epoch}, "
                f"validation_loss={best_validation_loss:.6f}, path={model_path}"
            )
        return training_loss_history, validation_loss_history

    def train_classifier(
            self,
            training_data,
            training_targets,
            validation_data,
            validation_targets,
            learning_rate=0.001,
            betas=(0.9, 0.999),
            batch_size=50,
            number_of_epochs=200,
            model_path=None,
    ):
        if model_path is not None and os.path.exists(model_path):
            if not ask('Model already exists in the path. Do you like to overwrite?'):
                sys.exit()

        print("classifier training...\n")

        train_dataset = TorchDataset(training_data, training_targets)
        validation_dataset = TorchDataset(validation_data, validation_targets)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        model = self.initiate_the_classifier()
        trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate, betas=betas)

        training_loss_history = np.zeros(number_of_epochs, np.float32)
        validation_loss_history = np.zeros(number_of_epochs, np.float32)
        training_accuracy_history = np.zeros(number_of_epochs, np.float32)
        validation_accuracy_history = np.zeros(number_of_epochs, np.float32)
        best_validation_loss = float("inf")
        best_epoch = 0
        start_time_of_training = time()
        print("Training started at:", datetime.now().strftime("%Y/%m/%d, %H:%M:%S"))
        sleep(0.1)
        for epoch in range(number_of_epochs):
            training_loss = 0.0
            validation_loss = 0.0
            training_accuracy = 0.0
            validation_accuracy = 0.0
            model.train()
            for input_batch, target_batch in tqdm(train_loader):
                optimizer.zero_grad()
                input_batch = input_batch.to(self.device)
                target_batch = target_batch.to(self.device)
                estimations_batch = model(input_batch)
                batch_loss = self.loss_number_of_sources_estimation(estimations_batch, target_batch)
                _require_finite_tensor(batch_loss, f"classifier training loss at epoch {epoch + 1}")
                batch_loss.backward()
                _clip_and_check_gradients(trainable_parameters, max_norm=1.0)
                optimizer.step()
                training_loss += batch_loss.item()

                probabilities_batch = tnf.softmax(estimations_batch, dim=1)
                true_number_of_sources_batch = self.source_counts_from_angle_targets(target_batch)
                estimated_number_of_sources_batch = torch.argmax(probabilities_batch, dim=1)
                estimated_number_of_sources_batch = self.source_counts_from_class_indices(
                    estimated_number_of_sources_batch
                )
                batch_accuracy = \
                    (true_number_of_sources_batch == estimated_number_of_sources_batch).float().mean().item()

                training_accuracy += batch_accuracy

            training_loss = training_loss / len(train_loader)
            if not np.isfinite(training_loss):
                raise FloatingPointError(f"Non-finite classifier training loss at epoch {epoch + 1}: {training_loss}")
            training_loss_history[epoch] = training_loss
            training_accuracy = training_accuracy / len(train_loader)
            training_accuracy_history[epoch] = training_accuracy

            model.eval()
            for input_batch, target_batch in validation_loader:
                with torch.no_grad():
                    input_batch = input_batch.to(self.device)
                    target_batch = target_batch.to(self.device)
                    estimations_batch = model(input_batch)
                    batch_loss = self.loss_number_of_sources_estimation(estimations_batch, target_batch)
                    _require_finite_tensor(batch_loss, f"classifier validation loss at epoch {epoch + 1}")
                    validation_loss += batch_loss.item()

                    probabilities_batch = tnf.softmax(estimations_batch, dim=1)
                    true_number_of_sources_batch = self.source_counts_from_angle_targets(target_batch)
                    estimated_number_of_sources_batch = torch.argmax(probabilities_batch, dim=1)
                    estimated_number_of_sources_batch = self.source_counts_from_class_indices(
                        estimated_number_of_sources_batch
                    )
                    batch_accuracy = \
                        (true_number_of_sources_batch == estimated_number_of_sources_batch).float().mean().item()

                    validation_accuracy += batch_accuracy

            validation_loss = validation_loss / len(validation_loader)
            if not np.isfinite(validation_loss):
                raise FloatingPointError(f"Non-finite classifier validation loss at epoch {epoch + 1}: {validation_loss}")
            validation_loss_history[epoch] = validation_loss
            validation_accuracy = validation_accuracy / len(validation_loader)
            validation_accuracy_history[epoch] = validation_accuracy
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch + 1
                _save_state_dict_checkpoint(model, model_path)

            print(f'|epoch={epoch + 1:3d}/{number_of_epochs:3d}'
                  f'|total_time={(time() - start_time_of_training) / 60:.2f}m'
                  f'|training_loss={training_loss:.4f}'
                  f'|validation_loss={validation_loss:.4f}\n'
                  f'|training_accuracy={training_accuracy:.4f}|validation_accuracy={validation_accuracy:.4f}|')
            sleep(0.1)

        print("Training ended at:", datetime.now().strftime("%Y/%m/%d, %H:%M:%S"))
        if model_path is not None:
            print(
                f"Best finite classifier checkpoint: epoch {best_epoch}, "
                f"validation_loss={best_validation_loss:.6f}, path={model_path}"
            )
        return training_loss_history, training_accuracy_history, validation_loss_history, validation_accuracy_history

    def plot(self, training, validation, ylabel):
        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(training, label='Training')
        plt.plot(validation, label='Validation')
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(self.name)
        plt.legend()
        plt.show()

    def source_counts_from_angle_targets(self, angle_targets):
        valid_angles = ~torch.isclose(
            angle_targets,
            torch.tensor(np.pi, device=angle_targets.device, dtype=angle_targets.dtype),
            atol=1e-5,
        )
        return torch.sum(valid_angles, dim=1).long()

    def class_indices_from_source_counts(self, source_counts):
        indices = torch.full_like(source_counts, fill_value=-1)
        for class_index, source_count in enumerate(self.classifier_source_counts):
            indices[source_counts == source_count] = class_index
        if torch.any(indices < 0):
            missing = torch.unique(source_counts[indices < 0]).detach().cpu().numpy().tolist()
            raise ValueError(
                f"Classifier source-count mapping {self.classifier_source_counts} "
                f"does not include source counts {missing}."
            )
        return indices

    def source_counts_from_class_indices(self, class_indices):
        source_counts = torch.tensor(
            self.classifier_source_counts,
            device=class_indices.device,
            dtype=class_indices.dtype,
        )
        return source_counts[class_indices]

    def loss_number_of_sources_estimation(self, estimations, true):
        true_number_of_sources = self.source_counts_from_angle_targets(true)
        true_class_indices = self.class_indices_from_source_counts(true_number_of_sources)
        criterion = torch.nn.CrossEntropyLoss()
        return criterion(estimations, true_class_indices)

    def load_regressor_model(self,
                             model_path):
        if not os.path.exists(model_path):
            print('There is no model in the path.')
            sys.exit()

        self.regressor_model = self.initiate_the_regressor().to(self.device)
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        output_size = _last_linear_output_size(state_dict, "peak_finder.")
        if output_size is not None:
            _replace_sequential_output_layer(
                self.regressor_model,
                "peak_finder",
                output_size,
                self.device,
            )
        self.regressor_model.load_state_dict(state_dict)
        self.regressor_model.eval()

    def load_classifier_model(self,
                              model_path):
        if not os.path.exists(model_path):
            print('There is no model in the path.')
            sys.exit()

        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        output_size = _last_linear_output_size(state_dict, "classifier.")
        if output_size is not None and output_size != len(self.classifier_source_counts):
            if output_size == 4:
                self.classifier_source_counts = (2, 3, 4, 5)
            else:
                self.classifier_source_counts = tuple(range(1, output_size + 1))

        self.classifier_model = self.initiate_the_classifier().to(self.device)
        self.classifier_model.load_state_dict(state_dict)
        self.classifier_model.eval()

    def estimate(self, received_signal, number_of_sources=None):
        if self.regressor_model is None:
            print('Model is not loaded. Load the model first.')
            sys.exit()

        with torch.no_grad():
            received_signal = torch.from_numpy(received_signal)
            received_signal = torch.cat([received_signal.real.float(),
                                         received_signal.imag.float()]).to(self.device)
            received_signal = received_signal.unsqueeze(dim=0).to(self.device)
            estimation, feature_for_number_of_sources_estimation = \
                self.regressor_model(received_signal)
            torch.cuda.synchronize()
            estimation = estimation.cpu().numpy()[0, :number_of_sources]
            if number_of_sources is None:
                number_of_sources_probabilities = tnf.softmax(self.classifier_model(received_signal), dim=1)
                predicted_class_index = torch.argmax(number_of_sources_probabilities, dim=1)
                number_of_sources = self.source_counts_from_class_indices(predicted_class_index)
                number_of_sources = number_of_sources.cpu().numpy()
        return estimation, number_of_sources
