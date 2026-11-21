"""Check the workbench spatial runner's stdin and JSON stdout contract."""

import json
import subprocess
import sys


def main() -> None:
    executable = sys.argv[1]
    values = [
        1, 1, 1, 1, 0.1,
        -1, 0, 0, 1, 0, 0, 0, 3, 0,
        0, -0.2, 0, 0, 0.2, 0, 0, 0, 0,
    ]
    encoded = " ".join(map(str, values)) + "\n"
    arguments = [executable, "orbit", "full", "50", "trace"]
    run = subprocess.run(arguments, input=encoded, text=True, capture_output=True, check=True)
    result = json.loads(run.stdout)
    assert result["ok"] and result["max_relative_energy_drift"] < 1e-10
    assert sum(result["work"]["macro_steps"]) == 50
    assert len(result["checkpoints"]) == 51
    assert result["final"] == result["checkpoints"][-1]
    assert result["final"]["requested"] == 0.1
    assert abs(result["final"]["achieved"] - 0.1) < 1e-14
    assert result["checkpoints"][0]["p"] == [[0, -0.2, 0], [0, 0.2, 0], [0, 0, 0]]

    invalid = subprocess.run(arguments, input=encoded + "extra", text=True, capture_output=True)
    assert invalid.returncode == 2 and not invalid.stdout
    print("Validated explicit initial state, 51 checkpoints, physical time, and invalid input exit.")


if __name__ == "__main__":
    main()
