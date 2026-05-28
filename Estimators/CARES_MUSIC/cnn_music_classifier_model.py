"""CNN-MUSIC source-count classifier.

Unlike TCN-MUSIC / MUSIC-Base / Trans-MUSIC, the CNN-MUSIC classifier does *not*
piggy-back on the regressor's intermediate features.  Instead it is exactly the
standalone CNNSourceCountModel (raw IQ in, source count out), which is trained
separately by `Estimators.CNN_SOURCE_COUNT.cnn_source_count.CNNSourceCountEstimator`.

To make weight-sharing trivial, this class is a thin subclass of
CNNSourceCountModel so the state-dict layout is byte-identical to
the matching standalone CNN source-count checkpoint.
"""
from Estimators.CNN_SOURCE_COUNT.cnn_source_count_model import CNNSourceCountModel


class ConvolutionalNeuralNetworkMUSICClassifierModel(CNNSourceCountModel):
    """Alias of CNNSourceCountModel under the CNN-MUSIC namespace.

    Forward signature: `forward(x)` where
        x: [batch, 2*number_of_ula_elements, snapshots]    (raw IQ)
        returns: [batch, number_of_classes]                (logits over configured source_counts)
    """

    pass
