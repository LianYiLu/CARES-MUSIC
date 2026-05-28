# CARE-MUSIC Source Code

This package contains the source code for CARE-MUSIC, a complex-valued
attention residual network assisted MUSIC model for DOA estimation.

Included code:

- `Estimators/CNN_MUSIC/`: CARE-MUSIC model, complex-valued layers,
  complex attention ResNet feature extractor, and the CNN-MUSIC wrapper.
- `Estimators/MUSIC_BASE/`: minimal base-class dependency used by the wrapper.
- `Estimators/CNN_SOURCE_COUNT/`: source-count model definitions required by
  the CARE-MUSIC wrapper when loading a source-count classifier.
- `utils/`: core utilities required by the model code.

Not included:

- trained weights or checkpoints;
- generated datasets;
- logs, result figures, or metric files;
- training launchers and evaluation scripts.

The main architecture is implemented in:

```text
Estimators/CNN_MUSIC/cnn_music_model.py
Estimators/CNN_MUSIC/complex_resnet_feature_extractor.py
Estimators/CNN_MUSIC/complex_layers.py
Estimators/CNN_MUSIC/complex_attention.py
```

The estimator wrapper is:

```text
Estimators/CNN_MUSIC/cnn_music.py
```

## Minimal Import

```python
import numpy as np
from Estimators.CNN_MUSIC import CARESMUSICModel
from utils.uniform_linear_array import UniformLinearArray

model = CARESMUSICModel(
    angle_grids=np.linspace(-np.pi / 2, np.pi / 2, 360, endpoint=False),
    rx_ula=UniformLinearArray(8),
    head_mode="legacy",
    feature_extractor="complex_attention_resnet",
)
```

