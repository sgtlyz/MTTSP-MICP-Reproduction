# README.md

## Overview

This project implements the two MIP formulations from the paper ["A Mixed-Integer Conic Program for the Moving-Target Traveling Salesman Problem based on a Graph of Convex Sets"
by Allen George Philip et al. (2023).](https://rap-lab.github.io/documents/publications/2024_IROS_MTTSP_MICP_Allen_cam.pdf) for solving the problem using Python and Gurobi.

## Requirements

- Gurobi Optimizer with license
- Dependencies: numpy, matplotlib, gurobipy

## Files

- `src/mttsp_solvers.py`: Functions for two formulations and helper functions
- `src/example.py`: Test case and visualization
- `src/test.py`: Test cases for correctness verification
- `visualization/demo.gif`: Example output GIF
- `visualization/mt_tsp_tour.gif`: New output GIF will be saved as this file

## Running

Run the example:

```bash
python src/example.py
```

## Output

- Printed results: Prints Gurobi's solving process, objective value, running time and path of agent for baseline(Big M) and GCS
- GIF: Animation of agent paths in `visualization/mt_tsp_tour.gif`

## gif Example

![demo](visualization/demo.gif)
The demo shows the path planning result for an agent visiting 15 moving targets.

### Parameters for Demo

The demo uses parameters from `make_toy_case()` in `src/example.py`:

- **Targets**: 15 moving targets with initial positions, velocities, and time windows (tmin, tmax).
- **Depot**: Starting point at (0.0, 0.0).
- **Total Time (T)**: 10.0
- **Max Velocity (v_max)**: 5

To reproduce the demo results, use these exact parameters in your solver calls.

## Testing

### Running Tests

The project includes a comprehensive test suite `src/test.py` for verifying the correctness of the solvers. Run the tests:

```bash
python src/test.py
```

### Test Categories

The test suite is organized into three categories:

#### Simple Inputs

Basic valid inputs that should work correctly:

- **Single target**: One stationary target
- **Two targets**: Two stationary targets  
- **Moving targets**: Two moving targets
- **Multiple targets (5)**: Complex scenario with 5 moving targets

#### Boundary Conditions

Edge cases and constraint limits:

- **Tight time windows**: Very narrow time windows
- **Velocity constraints**: Maximum velocity limits
- **Target near depot**: Target very close to starting point
- **Trajectory consistency**: Trajectory validation

#### Nonsense

Invalid inputs and infeasible cases:

- **Empty targets**: No targets to visit
- **Infeasible time windows**: Impossible time constraints
- **Insufficient speed**: Speed too slow to reach targets
- **Conflicting time windows**: Time windows that cannot be satisfied

### Test Output Example

```
Running Test Cases...

Simple inputs:
  ✓ Single target
  ✓ Two targets
  ✓ Moving targets
  ✓ Multiple targets (5)
  4 passed, 0 failed

Boundary conditions:
  ✓ Tight time windows
  ✓ Velocity constraints
  ✓ Target near depot
  ✓ Trajectory consistency
  4 passed, 0 failed

Nonsense:
  ✓ Empty targets
  ✓ Infeasible time windows
  ✓ Insufficient speed
  ✓ Conflicting time windows
  4 passed, 0 failed

Overall: 12 passed, 0 failed
✓ All tests passed!
```

### Custom Testing

If you need to test your own scenarios, you can add new test functions in `src/test.py`, or directly modify the parameters of existing test cases.

Test parameters description:

- `targets`: List of targets, each containing:
  - `id`: Target ID
  - `p0`: Initial position (x, y)
  - `v`: Velocity vector (vx, vy)
  - `tmin`, `tmax`: Time window
- `depot`: Starting position `{"p0": (x, y)}`
- `T`: Total time limit
- `v_max`: Agent maximum velocity

## Notes

- Ensure Gurobi license is configured
- Run `src/test.py` to verify the correctness of the code
- Modify parameters in `src/example.py` for different tests
