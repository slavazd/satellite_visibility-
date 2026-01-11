"""
Модульные тесты для расчёта видимости КА.

Тесты проверяют:
- Корректность преобразований координат
- Расчёт углов возвышения
- Граничные случаи
"""

import pytest
import numpy as np
from astropy.time import Time
import astropy.units as u
from astropy.coordinates import EarthLocation

import sys
sys.path.insert(0, 'src')

from time_conversion import jd_tt_from_j2000_to_time, get_time_info
from frames import eci_to_ecef, ecef_to_enu, geodetic_to_ecef, get_ecef_to_enu_matrix
from observer import GroundStation
from visibility import check_visibility, compute_elevation_azimuth


class TestTimeConversion:
    """Тесты преобразования времени."""
    
    def test_j2000_epoch(self):
        """Эпоха J2000 должна соответствовать 2000-01-01 12:00:00 TT."""
        time = jd_tt_from_j2000_to_time(0.0)
        assert time.jd == pytest.approx(2451545.0, rel=1e-10)
        
    def test_time_scale(self):
        """Проверка, что время в шкале TT."""
        time = jd_tt_from_j2000_to_time(8084.185608609847)
        assert time.scale == 'tt'
        
    def test_known_date(self):
        """Проверка известной даты."""
        # J2000 + 1 день = 2000-01-02 12:00:00 TT
        time = jd_tt_from_j2000_to_time(1.0)
        assert '2000-01-02' in time.iso


class TestCoordinateTransforms:
    """Тесты преобразований координат."""
    
    def test_geodetic_to_ecef_equator(self):
        """Точка на экваторе и нулевом меридиане."""
        ecef = geodetic_to_ecef(0.0, 0.0, 0.0)
        
        # Должна быть на положительной оси X
        assert ecef[0] > 6.3e6  # ~6378 км (экваториальный радиус)
        assert abs(ecef[1]) < 1e-3
        assert abs(ecef[2]) < 1e-3
        
    def test_geodetic_to_ecef_north_pole(self):
        """Северный полюс."""
        ecef = geodetic_to_ecef(90.0, 0.0, 0.0)
        
        # Должна быть на положительной оси Z
        assert abs(ecef[0]) < 1e-3
        assert abs(ecef[1]) < 1e-3
        assert ecef[2] > 6.35e6  # ~6357 км (полярный радиус)
        
    def test_ecef_to_enu_matrix_properties(self):
        """Матрица поворота должна быть ортогональной."""
        R = get_ecef_to_enu_matrix(45.0, 30.0)
        
        # R * R^T = I
        identity = R @ R.T
        assert np.allclose(identity, np.eye(3), atol=1e-10)
        
        # det(R) = 1
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)
        
    def test_ecef_to_enu_zenith(self):
        """Объект в зените должен иметь только компоненту Up."""
        # Наблюдатель на экваторе, нулевой меридиан
        observer_ecef = geodetic_to_ecef(0.0, 0.0, 0.0)
        
        # Объект прямо над наблюдателем (на оси X)
        satellite_ecef = observer_ecef * 1.1  # 10% выше
        
        enu = ecef_to_enu(satellite_ecef, observer_ecef, 0.0, 0.0)
        
        # Компоненты E и N должны быть ~0
        assert abs(enu[0]) < 1e-6 * np.linalg.norm(enu)
        assert abs(enu[1]) < 1e-6 * np.linalg.norm(enu)
        assert enu[2] > 0  # Up должен быть положительным


class TestVisibility:
    """Тесты расчёта видимости."""
    
    def test_zenith_elevation(self):
        """Объект в зените должен иметь elevation = 90°."""
        enu = np.array([0.0, 0.0, 1000.0])  # Только Up
        elev, az, range_m = compute_elevation_azimuth(enu)
        
        assert elev == pytest.approx(90.0, abs=1e-10)
        assert range_m == pytest.approx(1000.0, abs=1e-10)
        
    def test_horizon_elevation(self):
        """Объект на горизонте должен иметь elevation = 0°."""
        enu = np.array([1000.0, 0.0, 0.0])  # Только East
        elev, az, range_m = compute_elevation_azimuth(enu)
        
        assert elev == pytest.approx(0.0, abs=1e-10)
        
    def test_below_horizon(self):
        """Объект под горизонтом должен иметь отрицательный elevation."""
        enu = np.array([1000.0, 0.0, -100.0])  # East + Down
        elev, _, _ = compute_elevation_azimuth(enu)
        
        assert elev < 0
        
    def test_azimuth_north(self):
        """Объект на севере должен иметь азимут 0°."""
        enu = np.array([0.0, 1000.0, 0.0])  # Только North
        _, az, _ = compute_elevation_azimuth(enu)
        
        assert az == pytest.approx(0.0, abs=1e-10)
        
    def test_azimuth_east(self):
        """Объект на востоке должен иметь азимут 90°."""
        enu = np.array([1000.0, 0.0, 0.0])  # Только East
        _, az, _ = compute_elevation_azimuth(enu)
        
        assert az == pytest.approx(90.0, abs=1e-10)
        
    def test_azimuth_south(self):
        """Объект на юге должен иметь азимут 180°."""
        enu = np.array([0.0, -1000.0, 0.0])  # Только South (-North)
        _, az, _ = compute_elevation_azimuth(enu)
        
        assert az == pytest.approx(180.0, abs=1e-10)
        
    def test_azimuth_west(self):
        """Объект на западе должен иметь азимут 270°."""
        enu = np.array([-1000.0, 0.0, 0.0])  # Только West (-East)
        _, az, _ = compute_elevation_azimuth(enu)
        
        assert az == pytest.approx(270.0, abs=1e-10)
        
    def test_visibility_check_visible(self):
        """Объект выше порога должен быть виден."""
        enu = np.array([1000.0, 0.0, 500.0])  # elevation ~ 26.6°
        result = check_visibility(enu, min_elevation_deg=15.0)
        
        assert result.is_visible
        assert result.elevation_deg > 15.0
        
    def test_visibility_check_not_visible(self):
        """Объект ниже порога не должен быть виден."""
        enu = np.array([1000.0, 0.0, 100.0])  # elevation ~ 5.7°
        result = check_visibility(enu, min_elevation_deg=15.0)
        
        assert not result.is_visible
        assert result.elevation_deg < 15.0


class TestGroundStation:
    """Тесты класса наблюдателя."""
    
    def test_valid_coordinates(self):
        """Корректные координаты должны создавать объект."""
        station = GroundStation(45.0, -63.0, 100.0, "Test")
        
        assert station.latitude_deg == 45.0
        assert station.longitude_deg == -63.0
        assert station.height_m == 100.0
        
    def test_invalid_latitude(self):
        """Широта > 90° должна вызывать ошибку."""
        with pytest.raises(ValueError):
            GroundStation(95.0, 0.0)
            
    def test_invalid_longitude(self):
        """Долгота > 180° должна вызывать ошибку."""
        with pytest.raises(ValueError):
            GroundStation(0.0, 200.0)
            
    def test_ecef_position(self):
        """ECEF координаты должны иметь правильную величину."""
        station = GroundStation(45.0, 0.0, 0.0)
        ecef = station.ecef_position
        
        # Радиус должен быть ~6371 км
        radius = np.linalg.norm(ecef)
        assert 6.35e6 < radius < 6.38e6


class TestIntegration:
    """Интеграционные тесты полного расчёта."""
    
    def test_full_calculation(self):
        """Полный расчёт с данными из задания."""
        from config import (
            SATELLITE_POSITION_ECI,
            OBSERVATION_TIME_JD_TT,
            OBSERVER_LATITUDE_DEG,
            OBSERVER_LONGITUDE_DEG,
            OBSERVER_HEIGHT_M,
            MIN_ELEVATION_DEG
        )
        
        # Преобразование времени
        time = jd_tt_from_j2000_to_time(OBSERVATION_TIME_JD_TT)
        
        # ECI → ECEF
        position_ecef = eci_to_ecef(SATELLITE_POSITION_ECI, time)
        
        # Координаты наблюдателя
        observer = GroundStation(
            OBSERVER_LATITUDE_DEG,
            OBSERVER_LONGITUDE_DEG,
            OBSERVER_HEIGHT_M
        )
        observer_ecef = observer.ecef_position
        
        # ECEF → ENU
        position_enu = ecef_to_enu(
            position_ecef,
            observer_ecef,
            OBSERVER_LATITUDE_DEG,
            OBSERVER_LONGITUDE_DEG
        )
        
        # Расчёт видимости
        result = check_visibility(position_enu, MIN_ELEVATION_DEG)
        
        # Проверки
        assert isinstance(result.elevation_deg, float)
        assert isinstance(result.azimuth_deg, float)
        assert 0 <= result.azimuth_deg < 360
        assert result.range_m > 0
        
        # Спутник на орбите ~6700 км, дальность должна быть разумной
        assert result.range_m < 20e6  # < 20000 км


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
