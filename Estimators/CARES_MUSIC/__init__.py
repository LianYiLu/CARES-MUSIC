from Estimators.CNN_MUSIC.cnn_music import ConvolutionalNeuralNetworkMUSIC
from Estimators.CNN_MUSIC.cnn_music_classifier_model import (
    ConvolutionalNeuralNetworkMUSICClassifierModel,
)
from Estimators.CNN_MUSIC.cnn_music_model import ConvolutionalNeuralNetworkMUSICModel
from Estimators.CNN_MUSIC.complex_resnet_feature_extractor import (
    ComplexAttentionResNetFeatureExtractor,
    ComplexResNetAttentionFeatureExtractor,
)

CARESMUSIC = ConvolutionalNeuralNetworkMUSIC
CARESMUSICModel = ConvolutionalNeuralNetworkMUSICModel

__all__ = [
    "CARESMUSIC",
    "CARESMUSICModel",
    "ComplexAttentionResNetFeatureExtractor",
    "ComplexResNetAttentionFeatureExtractor",
    "ConvolutionalNeuralNetworkMUSIC",
    "ConvolutionalNeuralNetworkMUSICClassifierModel",
    "ConvolutionalNeuralNetworkMUSICModel",
]

