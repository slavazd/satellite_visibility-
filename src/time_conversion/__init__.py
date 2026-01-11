"""
Модуль конвертации временных шкал.

Обеспечивает преобразование юлианских дней (TT) от эпохи J2000
в объект astropy.Time с корректной обработкой временных шкал.

Временные шкалы:
- TT (Terrestrial Time) - равномерная атомная шкала для эфемерид
- UT1 - шкала, связанная с вращением Земли
- UTC - координированное всемирное время

Для преобразования ECI → ECEF необходимо знать угол вращения Земли (ERA),
который зависит от UT1. Разница ΔUT1 = UT1 - UTC берётся из бюллетеней IERS.
"""

from astropy.time import Time
from astropy.utils.iers import conf as iers_conf

# Включаем автоматическую загрузку данных IERS для ΔUT1
iers_conf.auto_download = True

# Эпоха J2000.0 в юлианских днях
J2000_EPOCH_JD = 2451545.0


def jd_tt_from_j2000_to_time(jd_tt_from_j2000: float) -> Time:
    """
    Преобразует юлианские дни (TT) от эпохи J2000 в объект astropy.Time.
    
    Parameters
    ----------
    jd_tt_from_j2000 : float
        Юлианские дни в шкале TT, отсчитанные от эпохи J2000.0
        (J2000.0 = 2000-01-01 12:00:00 TT = JD 2451545.0)
    
    Returns
    -------
    Time
        Объект astropy.Time в шкале TT.
        
    Notes
    -----
    astropy.Time автоматически загружает данные IERS (finals2000A)
    для получения ΔUT1 при преобразовании в UT1.
    
    Examples
    --------
    >>> t = jd_tt_from_j2000_to_time(8084.185608609847)
    >>> print(t.iso)
    2022-02-16 16:27:16.424
    """
    jd_tt_absolute = jd_tt_from_j2000 + J2000_EPOCH_JD
    return Time(jd_tt_absolute, format='jd', scale='tt')


def get_time_info(time: Time) -> dict:
    """
    Возвращает информацию о моменте времени в различных форматах.
    
    Parameters
    ----------
    time : Time
        Объект astropy.Time
        
    Returns
    -------
    dict
        Словарь с временем в различных форматах и шкалах
    """
    return {
        'iso_tt': time.iso,
        'iso_utc': time.utc.iso,
        'jd_tt': time.jd,
        'jd_ut1': time.ut1.jd,
        'mjd_tt': time.mjd,
        'delta_ut1_utc': time.delta_ut1_utc.value if hasattr(time.delta_ut1_utc, 'value') else time.delta_ut1_utc,
    }
