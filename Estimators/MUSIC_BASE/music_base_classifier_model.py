import torch.cuda
import torch.nn as nn


class MUSICBaseClassifierModel(nn.Module):
    def __init__(self,
                 regressor_model,
                 number_of_classes=4,
                 device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                 ):
        super(MUSICBaseClassifierModel, self).__init__()
        self.regressor_model = regressor_model
        self.number_of_classes = int(number_of_classes)

        self.classifier = nn.Sequential(
            nn.Linear(in_features=16, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=self.number_of_classes),
        ).to(device)

    def forward(self, x):
        with torch.no_grad():
            _, eigenvalues = self.regressor_model(x)

        eigenvalues = eigenvalues.detach()
        # [batch_size, 2M=16] -> [batch_size, number_of_classes]
        estimated_class = self.classifier(eigenvalues)
        return estimated_class
