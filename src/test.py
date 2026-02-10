"""
Test the correctness of MTTSP solvers

Test categories:
- Simple inputs: Basic valid inputs
- Boundary conditions: Edge cases and constraint limits
- Nonsense: Invalid inputs and infeasible cases
"""

import math
import time
from mttsp_solvers import solve_baseline, solve_gcs, build_trajectory


# ===== SIMPLE INPUTS =====

def test_single_target():
    """Simple input: Single stationary target"""
    targets = [
        {"id": 0, "p0": (5.0, 5.0), "v": (0.0, 0.0), "tmin": 1.0, "tmax": 5.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    assert baseline['path'] == ['s', 't0', 'sprime'], "Baseline path incorrect"
    assert gcs['path'] == ['s', 't0', 'sprime'], "GCS path incorrect"
    
    expected_dist = 2 * math.sqrt(5**2 + 5**2)
    assert abs(baseline['objective'] - expected_dist) < 1.0
    assert abs(gcs['objective'] - expected_dist) < 1.0
    
    return True


def test_two_targets():
    """Simple input: Two stationary targets"""
    targets = [
        {"id": 0, "p0": (3.0, 0.0), "v": (0.0, 0.0), "tmin": 0.0, "tmax": 10.0},
        {"id": 1, "p0": (0.0, 4.0), "v": (0.0, 0.0), "tmin": 0.0, "tmax": 10.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    assert 't0' in baseline['path'] and 't1' in baseline['path']
    assert 't0' in gcs['path'] and 't1' in gcs['path']
    
    assert len(baseline['path']) == 4
    assert len(gcs['path']) == 4
    
    assert abs(baseline['objective'] - gcs['objective']) < 2.0
    
    return True


def test_moving_targets():
    """Simple input: Two moving targets"""
    targets = [
        {"id": 0, "p0": (5.0, 5.0), "v": (1.0, 0.0), "tmin": 1.0, "tmax": 5.0},
        {"id": 1, "p0": (5.0, -5.0), "v": (0.0, 1.0), "tmin": 1.0, "tmax": 5.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    assert len(baseline['path']) == 4
    assert len(gcs['path']) == 4
    
    for target in targets:
        tid = f"t{target['id']}"
        assert target['tmin'] <= baseline['times'][tid] <= target['tmax']
        assert target['tmin'] <= gcs['times'][tid] <= target['tmax']
    
    return True


# ===== BOUNDARY CONDITIONS =====

def test_tight_time_windows():
    """Boundary condition: Tight time windows"""
    targets = [
        {"id": 0, "p0": (2.0, 0.0), "v": (0.0, 0.0), "tmin": 1.0, "tmax": 1.5},
        {"id": 1, "p0": (4.0, 0.0), "v": (0.0, 0.0), "tmin": 2.0, "tmax": 2.5}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    for target in targets:
        tid = f"t{target['id']}"
        baseline_time = baseline['times'][tid]
        gcs_time = gcs['times'][tid]
        
        assert target['tmin'] - 1e-6 <= baseline_time <= target['tmax'] + 1e-6
        assert target['tmin'] - 1e-6 <= gcs_time <= target['tmax'] + 1e-6
    
    return True


def test_velocity_constraints():
    """Boundary condition: Velocity constraint validation"""
    targets = [
        {"id": 0, "p0": (3.0, 0.0), "v": (0.0, 0.0), "tmin": 1.0, "tmax": 5.0},
        {"id": 1, "p0": (0.0, 4.0), "v": (0.0, 0.0), "tmin": 1.0, "tmax": 5.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 3.0  # Smaller maximum velocity
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    def check_velocity(solution, v_max):
        traj = build_trajectory(solution)
        for i in range(len(traj) - 1):
            t1, x1, y1 = traj[i]
            t2, x2, y2 = traj[i + 1]
            dt = t2 - t1
            if dt > 1e-6:
                distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                velocity = distance / dt
                assert velocity <= v_max + 1e-3
    
    check_velocity(baseline, v_max)
    check_velocity(gcs, v_max)
    
    return True


def test_edge_case_near_depot():
    """Boundary condition: Target very close to depot"""
    targets = [
        {"id": 0, "p0": (0.5, 0.5), "v": (0.0, 0.0), "tmin": 0.5, "tmax": 5.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    assert baseline['objective'] < 2.0
    assert gcs['objective'] < 2.0
    
    return True


def test_trajectory_consistency():
    """Boundary condition: Trajectory consistency check"""
    targets = [
        {"id": 0, "p0": (3.0, 4.0), "v": (0.2, -0.1), "tmin": 1.0, "tmax": 5.0},
        {"id": 1, "p0": (6.0, 2.0), "v": (-0.1, 0.3), "tmin": 1.0, "tmax": 5.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    traj_baseline = build_trajectory(baseline)
    traj_gcs = build_trajectory(gcs)
    
    assert len(traj_baseline) == len(baseline['path'])
    assert len(traj_gcs) == len(gcs['path'])
    
    for i in range(len(traj_baseline) - 1):
        assert traj_baseline[i][0] <= traj_baseline[i+1][0]
    for i in range(len(traj_gcs) - 1):
        assert traj_gcs[i][0] <= traj_gcs[i+1][0]
    
    assert abs(traj_baseline[0][1]) < 1e-6 and abs(traj_baseline[0][2]) < 1e-6
    assert abs(traj_gcs[0][1]) < 1e-6 and abs(traj_gcs[0][2]) < 1e-6
    
    return True


# ===== NONSENSE =====

def test_empty_targets():
    """Nonsense: Empty target list"""
    targets = []
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    # Should return path with only start and end
    assert baseline['path'] == ['s', 'sprime']
    assert gcs['path'] == ['s', 'sprime']
    
    # Objective should be 0 (no travel needed)
    assert baseline['objective'] == 0.0
    assert gcs['objective'] == 0.0
    
    return True


def test_infeasible_time_windows():
    """Nonsense: Infeasible time windows (overlapping impossible)"""
    targets = [
        {"id": 0, "p0": (10.0, 0.0), "v": (0.0, 0.0), "tmin": 1.0, "tmax": 2.0},
        {"id": 1, "p0": (20.0, 0.0), "v": (0.0, 0.0), "tmin": 1.5, "tmax": 2.5}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 3.0  # Very short total time
    v_max = 1.0  # Very slow speed
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    # Should be infeasible due to time and speed constraints
    assert baseline['objective'] == float('inf') or baseline['path'] is None
    assert gcs['objective'] == float('inf') or gcs['path'] is None
    
    return True


def test_insufficient_speed():
    """Nonsense: Insufficient speed to reach targets"""
    targets = [
        {"id": 0, "p0": (100.0, 0.0), "v": (0.0, 0.0), "tmin": 0.0, "tmax": 1.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 0.1  # Very slow speed
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    # Should be infeasible due to insufficient speed
    assert baseline['objective'] == float('inf') or baseline['path'] is None
    assert gcs['objective'] == float('inf') or gcs['path'] is None
    
    return True


def test_conflicting_time_windows():
    """Nonsense: Time windows that cannot be satisfied"""
    targets = [
        {"id": 0, "p0": (5.0, 0.0), "v": (0.0, 0.0), "tmin": 2.0, "tmax": 3.0},
        {"id": 1, "p0": (10.0, 0.0), "v": (0.0, 0.0), "tmin": 1.0, "tmax": 2.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 4.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False)
    
    # Time windows conflict with travel time requirements
    # May be infeasible depending on exact constraints
    # At minimum, check that if feasible, times are respected
    if baseline['path'] is not None:
        for target in targets:
            tid = f"t{target['id']}"
            assert target['tmin'] <= baseline['times'][tid] <= target['tmax']
    if gcs['path'] is not None:
        for target in targets:
            tid = f"t{target['id']}"
            assert target['tmin'] <= gcs['times'][tid] <= target['tmax']
    
    return True


def test_multiple_targets():
    """Simple input: Multiple targets scenario (5 targets)"""
    targets = [
        {"id": 0, "p0": (2.0, 3.0), "v": (0.1, -0.05), "tmin": 0.5, "tmax": 6.0},
        {"id": 1, "p0": (4.0, 1.0), "v": (-0.1, 0.1), "tmin": 0.5, "tmax": 6.0},
        {"id": 2, "p0": (5.0, 5.0), "v": (0.0, -0.1), "tmin": 0.5, "tmax": 6.0},
        {"id": 3, "p0": (1.0, 4.0), "v": (0.15, 0.0), "tmin": 0.5, "tmax": 6.0},
        {"id": 4, "p0": (6.0, 2.0), "v": (-0.05, 0.05), "tmin": 0.5, "tmax": 6.0}
    ]
    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5.0
    
    baseline = solve_baseline(targets, depot, T, v_max, verbose=False, time_limit=30.0)
    gcs = solve_gcs(targets, depot, T, v_max, verbose=False, time_limit=30.0)
    
    for i in range(len(targets)):
        assert f't{i}' in baseline['path']
        assert f't{i}' in gcs['path']
    
    assert len(baseline['path']) == len(targets) + 2
    assert len(gcs['path']) == len(targets) + 2
    
    return True


def run_all_tests():
    """Run all test cases organized by category"""
    print("Running Test Cases...")
    
    categories = {
        "Simple inputs": [
            ("Single target", test_single_target),
            ("Two targets", test_two_targets),
            ("Moving targets", test_moving_targets),
            ("Multiple targets (5)", test_multiple_targets),
        ],
        "Boundary conditions": [
            ("Tight time windows", test_tight_time_windows),
            ("Velocity constraints", test_velocity_constraints),
            ("Target near depot", test_edge_case_near_depot),
            ("Trajectory consistency", test_trajectory_consistency),
        ],
        "Nonsense": [
            ("Empty targets", test_empty_targets),
            ("Infeasible time windows", test_infeasible_time_windows),
            ("Insufficient speed", test_insufficient_speed),
            ("Conflicting time windows", test_conflicting_time_windows),
        ]
    }
    
    total_passed = 0
    total_failed = 0
    
    for category, tests in categories.items():
        print(f"\n{category}:")
        passed = 0
        failed = 0
        
        for name, test_func in tests:
            try:
                if test_func():
                    passed += 1
                    print(f"  ✓ {name}")
                else:
                    failed += 1
                    print(f"  ✗ {name}")
            except AssertionError as e:
                print(f"  ✗ {name}: {str(e)[:50]}...")
                failed += 1
            except Exception as e:
                print(f"  ✗ {name}: {str(e)[:50]}...")
                failed += 1
        
        print(f"  {passed} passed, {failed} failed")
        total_passed += passed
        total_failed += failed
    
    print(f"\nOverall: {total_passed} passed, {total_failed} failed")
    
    if total_failed == 0:
        print("✓ All tests passed!")
        return True
    else:
        print(f"✗ {total_failed} tests failed")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
