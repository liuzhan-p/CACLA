import argparse
import subprocess
import os
import csv
import time
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(description="Unified RL experiment runner")
    parser.add_argument("--algo", choices=["cacla", "ppo", "sac"], required=True)
    parser.add_argument("--env-id", type=str, default="CartPole-v1")
    parser.add_argument("--total-timesteps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--capture-video", action="store_true")
    parser.add_argument("--track", action="store_true", help="enable wandb tracking")
    args = parser.parse_args()

    # Create timestamped run directory
    run_name = f"{args.algo}_{args.env_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(f"runs/{run_name}", exist_ok=True)

    # Choose which algorithm to launch
    if args.algo == "ppo":
        cmd = [
            "python", "cleanrl/cleanrl/ppo_continuous_action.py",
            "--env-id", args.env_id,
            "--total-timesteps", str(args.total_timesteps)
        ]
    elif args.algo == "sac":
        cmd = [
            "python", "cleanrl/cleanrl/sac_continuous_action.py",
            "--env-id", args.env_id,
            "--total-timesteps", str(args.total_timesteps)
        ]
    elif args.algo == "cacla":
        cmd = [
            "python", "CACLA2/main.py",
            "--env-id", args.env_id,
            "--timesteps", str(args.total_timesteps),
            "--seed", str(args.seed)
        ]

    # Optional flags
    if args.capture_video:
        cmd.append("--capture-video")
    if args.track:
        cmd.append("--track")

    print("▶️ Running command:\n", " ".join(cmd))

    # Run the chosen algorithm
    try:
        subprocess.run(cmd, check=True)
        status = "done"
    except subprocess.CalledProcessError:
        status = "error"

    # CSV logging section
    os.makedirs("results", exist_ok=True)
    log_path = os.path.join("results", "experiment_log.csv")

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:  # Write header if file empty
            writer.writerow(["timestamp", "algo", "env_id", "timesteps", "status"])
        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            args.algo,
            args.env_id,
            args.total_timesteps,
            status
        ])
    print(f"✅ Logged run info to {log_path}")

if __name__ == "__main__":
    main()
