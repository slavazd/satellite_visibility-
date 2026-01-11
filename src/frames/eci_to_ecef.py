"""
Модуль преобразования координат ECI (GCRS) → ECEF (ITRS).

Системы координат:
- ECI (Earth-Centered Inertial) / GCRS (Geocentric Celestial Reference System):
  Инерциальная система, связанная с далёкими квазарами.
  Оси не вращаются вместе с Землёй.
  
- ECEF (Earth-Centered Earth-Fixed) / ITRS (International Terrestrial Reference System):
  Система, вращающаяся вместе с Землёй.
  Ось X направлена на нулевой меридиан.

Преобразование GCRS → ITRS включает:
1. Прецессию (IAU 2006) - медленное изменение ориентации оси вращения
2. Нутацию (IAU 2000A) - периодические колебания оси вращения
3. Вращение Земли (ERA) - угол вращения Земли от UT1
4. Полярное движение - смещение полюса относительно земной коры
"""

import numpy as np
from astropy.time import Time
from astropy.coordinates import (
    CartesianRepresentation,
    GCRS,
    ITRS
)
import astropy.units as u


def eci_to_ecef(position_eci: np.ndarray, time: Time) -> np.ndarray:
    """
    Преобразует координаты из ECI (GCRS) в ECEF (ITRS).
    
    Использует полную модель IAU 2006/2000A для прецессии и нутации,
    а также данные IERS для ΔUT1 и полярного движения.
    
    Parameters
    ----------
    position_eci : np.ndarray
        Координаты в системе ECI/GCRS [x, y, z] в метрах
    time : Time
        Момент времени (astropy.Time)
        
    Returns
    -------
    np.ndarray
        Координаты в системе ECEF/ITRS [x, y, z] в метрах
        
    Notes
    -----
    astropy автоматически применяет:
    - Прецессию по модели IAU 2006
    - Нутацию по модели IAU 2000A  
    - Earth Rotation Angle (ERA) из UT1
    - Полярное движение из IERS (если доступно)
    
    Examples
    --------
    >>> from astropy.time import Time
    >>> pos_eci = np.array([4435144.0, -2137297.0, 4670064.0])
    >>> t = Time(2459627.186, format='jd', scale='tt')
    >>> pos_ecef = eci_to_ecef(pos_eci, t)
    """
    # Создаём объект GCRS с координатами КА
    gcrs_coord = GCRS(
        CartesianRepresentation(
            x=position_eci[0] * u.m,
            y=position_eci[1] * u.m,
            z=position_eci[2] * u.m
        ),
        obstime=time
    )
    
    # Преобразуем в ITRS (ECEF)
    # astropy автоматически применяет полную цепочку преобразований
    itrs_coord = gcrs_coord.transform_to(ITRS(obstime=time))
    
    # Извлекаем декартовы координаты
    return np.array([
        itrs_coord.cartesian.x.to(u.m).value,
        itrs_coord.cartesian.y.to(u.m).value,
        itrs_coord.cartesian.z.to(u.m).value
    ])


def get_earth_rotation_angle(time: Time) -> float:
    """
    Вычисляет угол вращения Земли (ERA) для заданного момента времени.
    
    Parameters
    ----------
    time : Time
        Момент времени
        
    Returns
    -------
    float
        Угол вращения Земли в радианах
        
    Notes
    -----
    ERA (Earth Rotation Angle) - угол между CIO (Celestial Intermediate Origin)
    и TIO (Terrestrial Intermediate Origin), измеренный вдоль экватора CIP.
    """
    from astropy.coordinates import earth_orientation as eo
    
    # Получаем ERA в радианах
    era = eo.earth_rotation_angle(time.ut1)
    return era
