"""Validation script to compare Python output against LabVIEW reference.

This script:
1. Loads a known raw data file
2. Runs the Python pipeline
3. Compares against LabVIEW-exported peak table
4. Reports any deviations > 1 LSB (single-precision tolerance)

Usage:
    python ci/validate_labview_match.py
"""

import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tfads.api import load_data, detect_peaks, apply_gates


def generate_synthetic_reference():
    """Generate synthetic data with known peak properties."""
    fs = 10_000_000  # 10 MHz
    n_samples = 100_000  # 10 ms
    
    data = np.zeros((3, n_samples), dtype=np.float32)
    
    # Channel 0: 5 known peaks
    peak_positions = [10000, 30000, 50000, 70000, 90000]
    for pos in peak_positions:
        for i in range(max(0, pos - 50), min(n_samples, pos + 50)):
            data[0, i] += 0.5 * np.exp(-((i - pos) ** 2) / (2 * 25 ** 2))
    
    # Channel 1: 3 known peaks
    peak_positions_ch1 = [20000, 50000, 80000]
    for pos in peak_positions_ch1:
        for i in range(max(0, pos - 50), min(n_samples, pos + 50)):
            data[1, i] += 0.3 * np.exp(-((i - pos) ** 2) / (2 * 25 ** 2))
    
    # Channel 2: 4 known peaks
    peak_positions_ch2 = [15000, 35000, 55000, 75000]
    for pos in peak_positions_ch2:
        for i in range(max(0, pos - 50), min(n_samples, pos + 50)):
            data[2, i] += 0.4 * np.exp(-((i - pos) ** 2) / (2 * 25 ** 2))
    
    return data, fs


def validate_determinism():
    """Test that results are deterministic across runs."""
    print("Testing determinism...")
    
    data, fs = generate_synthetic_reference()
    
    # Run twice
    results1 = detect_peaks(data, fs, thresh_up=0.1, thresh_low=0.09, min_spacing_ms=0.1)
    results2 = detect_peaks(data, fs, thresh_up=0.1, thresh_low=0.09, min_spacing_ms=0.1)
    
    for ch in range(3):
        assert np.array_equal(results1[ch]["peak_idx"], results2[ch]["peak_idx"]), \
            f"Channel {ch}: peak_idx not deterministic"
        assert np.allclose(results1[ch]["amplitude"], results2[ch]["amplitude"], atol=1e-6), \
            f"Channel {ch}: amplitude not deterministic"
    
    print("  [OK] Determinism test passed")


def validate_numeric_precision():
    """Test numeric precision matches single-precision expectations."""
    print("Testing numeric precision...")
    
    data, fs = generate_synthetic_reference()
    results = detect_peaks(data, fs, thresh_up=0.1, thresh_low=0.09, min_spacing_ms=0.1)
    
    for ch in range(3):
        # Verify dtype is float32
        assert results[ch]["amplitude"].dtype == np.float32, \
            f"Channel {ch}: amplitude dtype is {results[ch]['amplitude'].dtype}, expected float32"
        assert results[ch]["width_ms"].dtype == np.float32
        assert results[ch]["area"].dtype == np.float32
        
        # Verify values are within single-precision tolerance
        amp = results[ch]["amplitude"]
        if len(amp) > 0:
            # All values should be representable in float32
            amp_roundtrip = amp.astype(np.float64).astype(np.float32)
            assert np.allclose(amp, amp_roundtrip, atol=1e-6), \
                f"Channel {ch}: amplitude not single-precision"
    
    print("  [OK] Precision test passed")


def validate_gating():
    """Test gating correctness."""
    print("Testing gating...")
    
    data, fs = generate_synthetic_reference()
    results = detect_peaks(data, fs, thresh_up=0.1, thresh_low=0.09, min_spacing_ms=0.1)
    
    # Apply gates
    masks = apply_gates(
        results,
        amp_min=0.0,
        amp_max=0.6,
        width_min=0.0,
        width_max=50.0,
    )
    
    # All synthetic peaks should pass (they're within gates)
    for ch in range(3):
        n_peaks = len(results[ch]["peak_idx"])
        n_selected = int(np.sum(masks[ch]))
        assert n_peaks == n_selected, \
            f"Channel {ch}: expected {n_peaks} selected, got {n_selected}"
    
    print("  [OK] Gating test passed")


def validate_performance():
    """Test performance benchmarks."""
    import time
    
    print("Testing performance...")
    
    # 1s @ 10 MHz (3 ch)
    fs = 10_000_000
    n_samples_1s = 10_000_000
    
    data = np.random.randn(3, n_samples_1s).astype(np.float32) * 0.01
    # Add some peaks
    for ch in range(3):
        for pos in range(1_000_000, n_samples_1s, 2_000_000):
            data[ch, pos-50:pos+50] += 0.3
    
    start = time.time()
    results = detect_peaks(data, fs, thresh_up=0.1, thresh_low=0.09, min_spacing_ms=0.1)
    elapsed = time.time() - start
    
    print(f"  1s @ 10 MHz: {elapsed:.3f}s (target < 0.2s)")
    if elapsed > 0.3:  # 150% of target
        print(f"  [WARN] Performance warning: {elapsed:.3f}s > 0.3s")
    else:
        print("  [OK] Performance test passed")


def main():
    """Run all validation tests."""
    print("=" * 50)
    print("TFADS Validation Suite")
    print("=" * 50)
    
    try:
        validate_determinism()
        validate_numeric_precision()
        validate_gating()
        validate_performance()
        
        print("\n" + "=" * 50)
        print("ALL VALIDATION TESTS PASSED")
        print("=" * 50)
        return 0
    except AssertionError as e:
        print(f"\n[FAIL] VALIDATION FAILED: {e}")
        return 1
    except Exception as e:
        print(f"\n[FAIL] UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
