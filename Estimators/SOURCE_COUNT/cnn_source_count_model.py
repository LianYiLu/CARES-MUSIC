import torch
import torch.nn as nn


class CNNSourceCountModel(nn.Module):
    def __init__(
            self,
            number_of_ula_elements=8,
            number_of_classes=7,
            dropout=0.3,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ):
        super(CNNSourceCountModel, self).__init__()
        input_channels = 2 * number_of_ula_elements
        self.network = nn.Sequential(
            nn.BatchNorm1d(input_channels),

            nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, number_of_classes),
        ).to(device)

    def forward(self, x):
        return self.network(x)
