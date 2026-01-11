"""
Модуль для работы с наземным наблюдателем.

Предоставляет класс GroundStation для представления
наземной станции наблюдения с её геодезическими координатами.
"""

import numpy as np
from dataclasses import dataclass
from astropy.coordinates import EarthLocation
import astropy.units as u


@dataclass
class GroundStation:
    """
    Наземная станция наблюдения.
    
    Attributes
    ----------
    latitude_deg : float
        Геодезическая широта [градусы], положительная к северу
    longitude_deg : float
        Долгота [градусы], положительная к востоку
    height_m : float
        Высота над эллипсоидом WGS84 [метры]
    name : str
        Название станции (опционально)
    """
    latitude_deg: float
    longitude_deg: float
    height_m: float = 0.0
    name: str = "Observer"
    
    def __post_init__(self):
        """Валидация координат."""
        if not -90 <= self.latitude_deg <= 90:
            raise ValueError(f"Широта должна быть в диапазоне [-90, 90], получено: {self.latitude_deg}")
        if not -180 <= self.longitude_deg <= 180:
            raise ValueError(f"Долгота должна быть в диапазоне [-180, 180], получено: {self.longitude_deg}")
    
    @property
    def earth_location(self) -> EarthLocation:
        """
        Возвращает объект astropy.EarthLocation.
        
        Returns
        -------
        EarthLocation
            Положение станции в формате astropy
        """
        return EarthLocation(
            lat=self.latitude_deg * u.deg,
            lon=self.longitude_deg * u.deg,
            height=self.height_m * u.m
        )
    
    @property
    def ecef_position(self) -> np.ndarray:
        """
        Возвращает координаты станции в системе ECEF.
        
        Returns
        -------
        np.ndarray
            Координаты [x, y, z] в метрах
        """
        loc = self.earth_location
        return np.array([
            loc.x.to(u.m).value,
            loc.y.to(u.m).value,
            loc.z.to(u.m).value
        ])
    
    @property
    def geodetic_rad(self) -> tuple:
        """
        Возвращает геодезические координаты в радианах.
        
        Returns
        -------
        tuple
            (широта_рад, долгота_рад, высота_м)
        """
        return (
            np.radians(self.latitude_deg),
            np.radians(self.longitude_deg),
            self.height_m
        )
    
    def __str__(self) -> str:
        """Строковое представление станции."""
        lat_dir = "N" if self.latitude_deg >= 0 else "S"
        lon_dir = "E" if self.longitude_deg >= 0 else "W"
        return (
            f"{self.name}: "
            f"{abs(self.latitude_deg):.6f}°{lat_dir}, "
            f"{abs(self.longitude_deg):.6f}°{lon_dir}, "
            f"h={self.height_m:.1f}m"
        )
