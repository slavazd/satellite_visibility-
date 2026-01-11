"""
Satellite Visibility Calculator

Программа для оценки видимости космического аппарата (КА)
с точки зрения наземного наблюдателя.

Основные возможности:
- Преобразование координат ECI (GCRS) → ECEF (ITRS) с учётом
  прецессии, нутации и вращения Земли
- Расчёт топоцентрических координат (ENU)
- Вычисление угла возвышения и азимута КА
- Проверка видимости по заданному порогу
"""

__version__ = "1.0.0"
__author__ = "Candidate"

from .config import (
    SATELLITE_POSITION_ECI,
    OBSERVATION_TIME_JD_TT,
    OBSERVER_LATITUDE_DEG,
    OBSERVER_LONGITUDE_DEG,
    OBSERVER_HEIGHT_M,
    MIN_ELEVATION_DEG
)

from .time_conversion import jd_tt_from_j2000_to_time, get_time_info
from .frames import eci_to_ecef, ecef_to_enu, geodetic_to_ecef
from .observer import GroundStation
from .visibility import check_visibility, compute_elevation_azimuth, VisibilityResult

__all__ = [
    # Config
    'SATELLITE_POSITION_ECI',
    'OBSERVATION_TIME_JD_TT',
    'OBSERVER_LATITUDE_DEG',
    'OBSERVER_LONGITUDE_DEG',
    'OBSERVER_HEIGHT_M',
    'MIN_ELEVATION_DEG',
    # Time
    'jd_tt_from_j2000_to_time',
    'get_time_info',
    # Frames
    'eci_to_ecef',
    'ecef_to_enu',
    'geodetic_to_ecef',
    # Observer
    'GroundStation',
    # Visibility
    'check_visibility',
    'compute_elevation_azimuth',
    'VisibilityResult',
]
