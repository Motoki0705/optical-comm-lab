"""Fixed datasets, label-free model inputs and windowing (``docs/dataset/README.md``)."""

from optical_comm.data.dataset import DatasetHandle, load_split
from optical_comm.data.schema import SPLITS, InputView, RecoveredSymbols, SequenceSplit
from optical_comm.data.windowing import ScalarNormalization, TrainingBatches, predict_split

__all__ = [
    "SPLITS",
    "DatasetHandle",
    "InputView",
    "RecoveredSymbols",
    "ScalarNormalization",
    "SequenceSplit",
    "TrainingBatches",
    "load_split",
    "predict_split",
]
