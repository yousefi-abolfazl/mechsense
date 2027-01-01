"""MechSense — vibration analysis and bearing fault detection in Python."""

from .analysis import (
    AnalysisReport,
    FaultFinding,
    SupportingPeak,
    compute_envelope_spectrum,
    compute_spectrum,
    detect_faults,
)
from .anomaly import AnomalyDetector, AnomalyResult, extract_features
from .bearing import (
    SKF_6205,
    BearingGeometry,
    CharacteristicFrequencies,
    fault_frequencies,
)
from .synthetic import generate_signal
from .trending import (
    SEVERITY_LEVELS,
    FaultTrend,
    TrendReport,
    severity_level,
    trend_severity,
    trend_signals,
)

__version__ = "0.6.0"

__all__ = [
    "AnalysisReport",
    "AnomalyDetector",
    "AnomalyResult",
    "BearingGeometry",
    "CharacteristicFrequencies",
    "FaultFinding",
    "FaultTrend",
    "SEVERITY_LEVELS",
    "SKF_6205",
    "SupportingPeak",
    "TrendReport",
    "__version__",
    "compute_envelope_spectrum",
    "compute_spectrum",
    "detect_faults",
    "extract_features",
    "fault_frequencies",
    "generate_signal",
    "severity_level",
    "trend_severity",
    "trend_signals",
]
