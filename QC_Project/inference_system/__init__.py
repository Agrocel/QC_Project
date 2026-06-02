"""
inference_system
================
Industrial AI Co-Pilot for Mahalaabh (FCO DRY SOPM) Manufacturing.

Modular production-grade inference system that converts incoming QC data
into FCO failure risk predictions, root-cause explanations, and
operational recommendations.

Modules:
    data_loader          - File ingestion & schema validation
    feature_engineering  - Replicates exact training feature pipeline
    prediction_engine    - Loads model bundle and produces predictions
    risk_engine          - Composite risk scoring & risk levels
    rootcause_engine     - SHAP + feature-deviation root-cause analysis
    recommendation_engine- Rule-based industrial recommendations
    reporting_engine     - Excel/CSV/text report generation
"""

__version__ = "1.0.0"
__author__  = "Agrocel Industrial AI Platform"

from .data_loader          import DataLoader
from .feature_engineering  import FeatureEngineer
from .prediction_engine    import PredictionEngine
from .risk_engine          import RiskEngine
from .rootcause_engine     import RootCauseEngine
from .recommendation_engine import RecommendationEngine
from .reporting_engine     import ReportingEngine
from .early_warning_engine import EarlyWarningEngine

__all__ = [
    "DataLoader", "FeatureEngineer", "PredictionEngine",
    "RiskEngine", "RootCauseEngine",
    "RecommendationEngine", "ReportingEngine",
    "EarlyWarningEngine",
]
