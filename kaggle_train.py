import subprocess


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


run(["python", "scripts/prepare_dataset.py"])
run(["python", "scripts/train.py", "--device", "cuda"])
run(["python", "scripts/eval.py", "--device", "cuda"])
run(
    [
        "python",
        "scripts/predict.py",
        "#FF5733",
        "#3498DB",
        "#111111",
        "#FAEBD7",
        "--device",
        "cuda",
    ]
)

