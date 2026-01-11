"""
Модуль преобразования координат ECEF → ENU (топоцентрическая система).

Системы координат:
- ECEF (Earth-Centered Earth-Fixed):
  Начало в центре Земли, ось Z к северному полюсу,
  ось X к пересечению экватора и нулевого меридиана.
  
- ENU (East-North-Up):
  Локальная топоцентрическая система наблюдателя.
  Начало в точке наблюдателя на поверхности Земли.
  - E (East): на восток, вдоль параллели
  - N (North): на север, вдоль меридиана  
  - U (Up): вертикально вверх (по нормали к эллипсоиду)

Преобразование используется для расчёта азимута и угла возвышения КА.
"""

import numpy as np
from astropy.coordinates import EarthLocation
import astropy.units as u


def get_ecef_to_enu_matrix(latitude_deg: float, longitude_deg: float) -> np.ndarray:
    """
    Вычисляет матрицу поворота из ECEF в ENU.
    
    Parameters
    ----------
    latitude_deg : float
        Геодезическая широта наблюдателя [градусы]
    longitude_deg : float
        Долгота наблюдателя [градусы]
        
    Returns
    -------
    np.ndarray
        Матрица поворота 3x3 из ECEF в ENU
        
    Notes
    -----
    Матрица преобразования:
    
    R = | -sin(λ)         cos(λ)          0       |
        | -sin(φ)cos(λ)  -sin(φ)sin(λ)   cos(φ)  |
        |  cos(φ)cos(λ)   cos(φ)sin(λ)   sin(φ)  |
        
    где φ - широта, λ - долгота (в радианах)
    """
    lat = np.radians(latitude_deg)
    lon = np.radians(longitude_deg)
    
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)
    
    # Матрица поворота ECEF → ENU
    R = np.array([
        [-sin_lon,           cos_lon,          0      ],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon,  cos_lat * sin_lon,  sin_lat]
    ])
    
    return R


def ecef_to_enu(
    position_ecef: np.ndarray,
    observer_ecef: np.ndarray,
    latitude_deg: float,
    longitude_deg: float
) -> np.ndarray:
    """
    Преобразует координаты из ECEF в локальную ENU систему наблюдателя.
    
    Parameters
    ----------
    position_ecef : np.ndarray
        Координаты объекта в ECEF [x, y, z] в метрах
    observer_ecef : np.ndarray
        Координаты наблюдателя в ECEF [x, y, z] в метрах
    latitude_deg : float
        Геодезическая широта наблюдателя [градусы]
    longitude_deg : float
        Долгота наблюдателя [градусы]
        
    Returns
    -------
    np.ndarray
        Координаты объекта в системе ENU [East, North, Up] в метрах
        относительно наблюдателя
        
    Examples
    --------
    >>> sat_ecef = np.array([1000000.0, 2000000.0, 6000000.0])
    >>> obs_ecef = np.array([4000000.0, 1000000.0, 4500000.0])
    >>> enu = ecef_to_enu(sat_ecef, obs_ecef, 45.0, 14.0)
    """
    # Вектор от наблюдателя к объекту в ECEF
    delta_ecef = position_ecef - observer_ecef
    
    # Матрица поворота
    R = get_ecef_to_enu_matrix(latitude_deg, longitude_deg)
    
    # Преобразуем в ENU
    enu = R @ delta_ecef
    
    return enu


def geodetic_to_ecef(
    latitude_deg: float,
    longitude_deg: float,
    height_m: float = 0.0
) -> np.ndarray:
    """
    Преобразует геодезические координаты в ECEF.
    
    Использует эллипсоид WGS84.
    
    Parameters
    ----------
    latitude_deg : float
        Геодезическая широта [градусы]
    longitude_deg : float
        Долгота [градусы]
    height_m : float, optional
        Высота над эллипсоидом WGS84 [метры], по умолчанию 0
        
    Returns
    -------
    np.ndarray
        Координаты в ECEF [x, y, z] в метрах
        
    Notes
    -----
    Использует astropy.coordinates.EarthLocation для точного
    преобразования с учётом эллипсоида WGS84.
    """
    location = EarthLocation(
        lat=latitude_deg * u.deg,
        lon=longitude_deg * u.deg,
        height=height_m * u.m
    )
    
    return np.array([
        location.x.to(u.m).value,
        location.y.to(u.m).value,
        location.z.to(u.m).value
    ])
