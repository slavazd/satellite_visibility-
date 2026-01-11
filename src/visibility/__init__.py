"""
Модуль расчёта видимости космического аппарата.

Вычисляет угол возвышения (elevation) и азимут КА
относительно наземного наблюдателя.

Угол возвышения:
- 0° - объект на горизонте
- 90° - объект в зените
- отрицательные значения - объект под горизонтом

Азимут:
- 0° (360°) - север
- 90° - восток
- 180° - юг
- 270° - запад
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class VisibilityResult:
    """
    Результат расчёта видимости КА.
    
    Attributes
    ----------
    elevation_deg : float
        Угол возвышения над горизонтом [градусы]
    azimuth_deg : float
        Азимут [градусы], отсчёт от севера по часовой стрелке
    range_m : float
        Наклонная дальность до КА [метры]
    is_visible : bool
        Флаг видимости (elevation >= min_elevation)
    min_elevation_deg : float
        Минимальный угол возвышения для видимости [градусы]
    """
    elevation_deg: float
    azimuth_deg: float
    range_m: float
    is_visible: bool
    min_elevation_deg: float
    
    def __str__(self) -> str:
        """Форматированный вывод результата."""
        visibility_str = "виден" if self.is_visible else "не виден"
        return (
            f"Угол возвышения: {self.elevation_deg:.1f} градусов, "
            f"КА {visibility_str}"
        )
    
    def detailed_str(self) -> str:
        """Детальный вывод результата."""
        visibility_str = "ВИДЕН" if self.is_visible else "НЕ ВИДЕН"
        return (
            f"╔══════════════════════════════════════════════╗\n"
            f"║         РЕЗУЛЬТАТ РАСЧЁТА ВИДИМОСТИ          ║\n"
            f"╠══════════════════════════════════════════════╣\n"
            f"║  Угол возвышения:  {self.elevation_deg:>8.3f}°               ║\n"
            f"║  Азимут:           {self.azimuth_deg:>8.3f}°               ║\n"
            f"║  Дальность:        {self.range_m/1000:>8.1f} км             ║\n"
            f"╠══════════════════════════════════════════════╣\n"
            f"║  Порог видимости:  {self.min_elevation_deg:>8.1f}°               ║\n"
            f"║  Статус: КА {visibility_str:^10}                  ║\n"
            f"╚══════════════════════════════════════════════╝"
        )


def compute_elevation_azimuth(enu: np.ndarray) -> Tuple[float, float, float]:
    """
    Вычисляет угол возвышения и азимут из координат ENU.
    
    Parameters
    ----------
    enu : np.ndarray
        Координаты объекта в системе ENU [East, North, Up] в метрах
        
    Returns
    -------
    tuple
        (elevation_deg, azimuth_deg, range_m)
        - elevation_deg: угол возвышения [градусы]
        - azimuth_deg: азимут [градусы], 0-360
        - range_m: наклонная дальность [метры]
        
    Notes
    -----
    Угол возвышения вычисляется как:
        elevation = arctan2(Up, sqrt(East² + North²))
    или эквивалентно:
        elevation = arcsin(Up / range)
        
    Азимут вычисляется как:
        azimuth = arctan2(East, North)
    с приведением к диапазону [0, 360)
    """
    east, north, up = enu
    
    # Наклонная дальность
    range_m = np.linalg.norm(enu)
    
    if range_m < 1e-10:
        raise ValueError("Объект находится в точке наблюдателя (нулевая дальность)")
    
    # Горизонтальная дальность
    horizontal_range = np.sqrt(east**2 + north**2)
    
    # Угол возвышения
    # Используем arctan2 для численной стабильности
    elevation_rad = np.arctan2(up, horizontal_range)
    elevation_deg = np.degrees(elevation_rad)
    
    # Азимут (от севера по часовой стрелке)
    azimuth_rad = np.arctan2(east, north)
    azimuth_deg = np.degrees(azimuth_rad)
    
    # Приводим азимут к диапазону [0, 360)
    if azimuth_deg < 0:
        azimuth_deg += 360.0
    
    return elevation_deg, azimuth_deg, range_m


def check_visibility(
    enu: np.ndarray,
    min_elevation_deg: float = 0.0
) -> VisibilityResult:
    """
    Проверяет видимость объекта и возвращает полный результат.
    
    Parameters
    ----------
    enu : np.ndarray
        Координаты объекта в системе ENU [East, North, Up] в метрах
    min_elevation_deg : float, optional
        Минимальный угол возвышения для видимости [градусы],
        по умолчанию 0 (горизонт)
        
    Returns
    -------
    VisibilityResult
        Результат расчёта с углом возвышения, азимутом и статусом видимости
    """
    elevation_deg, azimuth_deg, range_m = compute_elevation_azimuth(enu)
    
    is_visible = elevation_deg >= min_elevation_deg
    
    return VisibilityResult(
        elevation_deg=elevation_deg,
        azimuth_deg=azimuth_deg,
        range_m=range_m,
        is_visible=is_visible,
        min_elevation_deg=min_elevation_deg
    )
