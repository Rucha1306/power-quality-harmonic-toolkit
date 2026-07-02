import sys
import os
import math

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.harmonic_analysis import (
    generate_synthetic_waveform,
    compute_harmonic_spectrum,
    compute_thd,
    check_voltage_thd_compliance,
    check_current_tdd_compliance,
)


def test_clean_sine_has_near_zero_thd():
    t, signal = generate_synthetic_waveform(harmonics={})  # pure 50 Hz sine
    spectrum = compute_harmonic_spectrum(t, signal, fundamental_hz=50.0)
    thd = compute_thd(spectrum)
    assert thd < 0.5, f"Expected near-zero THD for clean sine, got {thd:.2f}%"


def test_known_harmonic_content_recovers_expected_thd():
    # 10% 3rd harmonic + 5% 5th harmonic -> THD should be sqrt(0.10^2+0.05^2)*100 ~= 11.18%
    t, signal = generate_synthetic_waveform(harmonics={3: 0.10, 5: 0.05})
    spectrum = compute_harmonic_spectrum(t, signal, fundamental_hz=50.0)
    thd = compute_thd(spectrum)
    expected = math.sqrt(0.10 ** 2 + 0.05 ** 2) * 100
    assert abs(thd - expected) < 0.5, f"Expected ~{expected:.2f}%, got {thd:.2f}%"


def test_voltage_compliance_check_flags_violation():
    result = check_voltage_thd_compliance(10.0, voltage_level="low_voltage_under_1kV")
    assert result["compliant"] is False
    assert result["limit_percent"] == 8.0


def test_voltage_compliance_check_passes_within_limit():
    result = check_voltage_thd_compliance(4.0, voltage_level="low_voltage_under_1kV")
    assert result["compliant"] is True


def test_current_tdd_compliance_bracket_selection():
    result = check_current_tdd_compliance(tdd_percent=6.0, isc_over_il_ratio=15)
    assert result["limit_percent"] == 5.0
    assert result["compliant"] is False

    result2 = check_current_tdd_compliance(tdd_percent=6.0, isc_over_il_ratio=40)
    assert result2["limit_percent"] == 8.0
    assert result2["compliant"] is True


if __name__ == "__main__":
    test_clean_sine_has_near_zero_thd()
    test_known_harmonic_content_recovers_expected_thd()
    test_voltage_compliance_check_flags_violation()
    test_voltage_compliance_check_passes_within_limit()
    test_current_tdd_compliance_bracket_selection()
    print("All tests passed.")
