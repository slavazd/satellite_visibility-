#!/usr/bin/env python3
"""
Главный модуль программы расчёта видимости КА.

Определяет, находится ли космический аппарат выше заданного угла
возвышения над горизонтом в указанный момент времени.

Алгоритм:
1. Преобразование времени JD (TT) от J2000 → astropy.Time
2. Преобразование координат КА: ECI (GCRS) → ECEF (ITRS)
3. Вычисление координат наблюдателя в ECEF
4. Преобразование в топоцентрическую систему ENU
5. Расчёт угла возвышения и проверка видимости
"""

import numpy as np
from typing import Optional

# Импорты из модулей проекта
from config import (
    SATELLITE_POSITION_ECI,
    OBSERVATION_TIME_JD_TT,
    OBSERVER_LATITUDE_DEG,
    OBSERVER_LONGITUDE_DEG,
    OBSERVER_HEIGHT_M,
    MIN_ELEVATION_DEG
)
from time_conversion import jd_tt_from_j2000_to_time, get_time_info
from frames import eci_to_ecef, ecef_to_enu, geodetic_to_ecef
from observer import GroundStation
from visibility import check_visibility, VisibilityResult


def compute_satellite_visibility(
    position_eci: np.ndarray,
    jd_tt_from_j2000: float,
    observer_lat: float,
    observer_lon: float,
    observer_height: float = 0.0,
    min_elevation: float = 0.0,
    verbose: bool = True
) -> VisibilityResult:
    """
    Вычисляет видимость КА для наземного наблюдателя.
    
    Parameters
    ----------
    position_eci : np.ndarray
        Координаты КА в системе ECI J2000 [x, y, z] в метрах
    jd_tt_from_j2000 : float
        Момент наблюдения в юлианских днях (TT) от эпохи J2000
    observer_lat : float
        Широта наблюдателя [градусы], положительная к северу
    observer_lon : float
        Долгота наблюдателя [градусы], положительная к востоку
    observer_height : float, optional
        Высота наблюдателя над эллипсоидом WGS84 [метры]
    min_elevation : float, optional
        Минимальный угол возвышения для видимости [градусы]
    verbose : bool, optional
        Выводить промежуточные результаты
        
    Returns
    -------
    VisibilityResult
        Результат расчёта видимости
    """
    
    # ═══════════════════════════════════════════════════════════════════
    # Шаг 1: Преобразование времени
    # ═══════════════════════════════════════════════════════════════════
    time = jd_tt_from_j2000_to_time(jd_tt_from_j2000)
    
    if verbose:
        time_info = get_time_info(time)
        print("=" * 60)
        print("ВХОДНЫЕ ДАННЫЕ")
        print("=" * 60)
        print(f"Координаты КА (ECI J2000):")
        print(f"  X = {position_eci[0]:>15.3f} м")
        print(f"  Y = {position_eci[1]:>15.3f} м")
        print(f"  Z = {position_eci[2]:>15.3f} м")
        print(f"  |r| = {np.linalg.norm(position_eci)/1000:>12.3f} км")
        print()
        print(f"Момент наблюдения:")
        print(f"  JD (TT) от J2000: {jd_tt_from_j2000}")
        print(f"  Дата/время (TT):  {time_info['iso_tt']}")
        print(f"  Дата/время (UTC): {time_info['iso_utc']}")
        print(f"  ΔUT1 = UT1-UTC:   {time_info['delta_ut1_utc']:.6f} с")
        print()
    
    # ═══════════════════════════════════════════════════════════════════
    # Шаг 2: Создание объекта наблюдателя
    # ═══════════════════════════════════════════════════════════════════
    observer = GroundStation(
        latitude_deg=observer_lat,
        longitude_deg=observer_lon,
        height_m=observer_height,
        name="Ground Station"
    )
    
    if verbose:
        print(f"Наблюдатель: {observer}")
        print()
    
    # ═══════════════════════════════════════════════════════════════════
    # Шаг 3: Преобразование ECI → ECEF
    # ═══════════════════════════════════════════════════════════════════
    position_ecef = eci_to_ecef(position_eci, time)
    
    if verbose:
        print("=" * 60)
        print("ПРЕОБРАЗОВАНИЯ КООРДИНАТ")
        print("=" * 60)
        print(f"Координаты КА (ECEF/ITRS):")
        print(f"  X = {position_ecef[0]:>15.3f} м")
        print(f"  Y = {position_ecef[1]:>15.3f} м")
        print(f"  Z = {position_ecef[2]:>15.3f} м")
        print()
    
    # ═══════════════════════════════════════════════════════════════════
    # Шаг 4: Получение координат наблюдателя в ECEF
    # ═══════════════════════════════════════════════════════════════════
    observer_ecef = observer.ecef_position
    
    if verbose:
        print(f"Координаты наблюдателя (ECEF):")
        print(f"  X = {observer_ecef[0]:>15.3f} м")
        print(f"  Y = {observer_ecef[1]:>15.3f} м")
        print(f"  Z = {observer_ecef[2]:>15.3f} м")
        print()
    
    # ═══════════════════════════════════════════════════════════════════
    # Шаг 5: Преобразование ECEF → ENU
    # ═══════════════════════════════════════════════════════════════════
    position_enu = ecef_to_enu(
        position_ecef,
        observer_ecef,
        observer_lat,
        observer_lon
    )
    
    if verbose:
        print(f"Координаты КА относительно наблюдателя (ENU):")
        print(f"  East  = {position_enu[0]:>15.3f} м")
        print(f"  North = {position_enu[1]:>15.3f} м")
        print(f"  Up    = {position_enu[2]:>15.3f} м")
        print()
    
    # ═══════════════════════════════════════════════════════════════════
    # Шаг 6: Расчёт угла возвышения и проверка видимости
    # ═══════════════════════════════════════════════════════════════════
    result = check_visibility(position_enu, min_elevation)
    
    if verbose:
        print("=" * 60)
        print("РЕЗУЛЬТАТ")
        print("=" * 60)
        print(result.detailed_str())
        print()
    
    return result


def main():
    """Точка входа программы."""
    
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     РАСЧЁТ ВИДИМОСТИ КОСМИЧЕСКОГО АППАРАТА              ║")
    print("║     с учётом прецессии, нутации и данных IERS           ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    
    # Выполняем расчёт с параметрами из config.py
    result = compute_satellite_visibility(
        position_eci=SATELLITE_POSITION_ECI,
        jd_tt_from_j2000=OBSERVATION_TIME_JD_TT,
        observer_lat=OBSERVER_LATITUDE_DEG,
        observer_lon=OBSERVER_LONGITUDE_DEG,
        observer_height=OBSERVER_HEIGHT_M,
        min_elevation=MIN_ELEVATION_DEG,
        verbose=True
    )
    
    # Вывод в требуемом формате
    print("=" * 60)
    print("ОТВЕТ (в формате задания):")
    print("=" * 60)
    print(f">>> {result}")
    print()
    
    return result


if __name__ == "__main__":
    main()
