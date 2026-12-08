"""crucible_higgs.engine.drama3 - Fish Audio Drama 3 (CRU-54).

`engine.Drama3Engine` is `HiggsV3Engine`'s render surface over audio.cpp's
`audiocpp_server` (`served.AudiocppServedBackend`). Importing this package costs no
torch and no MLX.
"""
from .engine import (
    Drama3Config,
    Drama3Defaults,
    Drama3Engine,
    drama3_config_from_worker_kwargs,
    drama3_stop_policy,
)
from .served import AudiocppServedBackend, Drama3ServerDown, Drama3ServerError

__all__ = [
    'AudiocppServedBackend',
    'Drama3Config',
    'Drama3Defaults',
    'Drama3Engine',
    'Drama3ServerDown',
    'Drama3ServerError',
    'drama3_config_from_worker_kwargs',
    'drama3_stop_policy',
]
