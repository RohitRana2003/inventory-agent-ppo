"""Train a PPO policy for pharmaceutical inventory management.

Usage:
    # Train with default settings (50,000 timesteps, all drugs)
    python -m inventory_agent.rl.train

    # Train for longer
    python -m inventory_agent.rl.train --timesteps 200000

    # Train for a specific drug only
    python -m inventory_agent.rl.train --drug D004

    # Train and evaluate
    python -m inventory_agent.rl.train --eval

The trained model is saved to inventory_agent/rl/ppo_pharma_policy.zip
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def train(
    timesteps: int = 50_000,
    drug_id: str | None = None,
    episode_length: int = 90,
    save_path: str | None = None,
    verbose: int = 1,
) -> "PPO":
    """Train a PPO policy on the PharmaInventoryEnv.

    Args:
        timesteps: Total training timesteps across all episodes.
        drug_id: Train on a specific drug, or None for all drugs.
        episode_length: Days per episode.
        save_path: Where to save the trained model.
        verbose: 0 = silent, 1 = progress bar, 2 = detailed.

    Returns:
        The trained PPO model.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor

    from inventory_agent.rl.env import MultiDrugPharmaEnv, PharmaInventoryEnv

    # ── Create environment ────────────────────────────────────────────
    if drug_id:
        print(f"\n[*] Training PPO for drug: {drug_id}")
        env = PharmaInventoryEnv(drug_id=drug_id, episode_length=episode_length)
    else:
        print(f"\n[*] Training PPO across ALL drugs (random per episode)")
        env = MultiDrugPharmaEnv(episode_length=episode_length)

    env = Monitor(env)

    # ── PPO hyperparameters ───────────────────────────────────────────
    # These are tuned for our small state/action space:
    #   - Small learning rate (3e-4) for stable convergence
    #   - n_steps=2048: collect 2048 transitions before each update
    #   - batch_size=64: standard mini-batch for PPO updates
    #   - n_epochs=10: number of passes over collected data per update
    #   - gamma=0.99: high discount factor (future rewards matter)
    #   - clip_range=0.2: standard PPO clipping
    #   - ent_coef=0.01: slight entropy bonus for exploration

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=verbose,
        policy_kwargs={
            "net_arch": [64, 64],  # 2 hidden layers, 64 neurons each
        },
    )

    print(f"    Timesteps   : {timesteps:,}")
    print(f"    Episode len : {episode_length} days")
    print(f"    Network     : MLP [5] -> [64] -> [64] -> [5]")
    print(f"    Hyperparams : lr=3e-4, gamma=0.99, clip=0.2, ent=0.01")
    print()

    # ── Train ─────────────────────────────────────────────────────────
    start = time.time()
    model.learn(total_timesteps=timesteps)
    elapsed = time.time() - start

    print(f"\n[+] Training complete in {elapsed:.1f}s")
    print(f"    Episodes  : ~{timesteps // episode_length}")
    print(f"    Per episode: {elapsed / (timesteps / episode_length):.2f}s")

    # ── Save ──────────────────────────────────────────────────────────
    if save_path is None:
        save_path = str(Path(__file__).parent / "ppo_pharma_policy")

    model.save(save_path)
    print(f"[+] Model saved to: {save_path}.zip")

    return model


def evaluate(
    model_path: str | None = None,
    n_episodes: int = 20,
    drug_id: str | None = None,
    episode_length: int = 90,
    verbose: bool = True,
) -> dict:
    """Evaluate a trained PPO model and compare with the heuristic.

    Args:
        model_path: Path to saved model. None = use default location.
        n_episodes: Number of evaluation episodes.
        drug_id: Evaluate on specific drug or all.
        episode_length: Days per episode.
        verbose: Print results.

    Returns:
        Dict with evaluation metrics.
    """
    from stable_baselines3 import PPO

    from inventory_agent.rl.env import ACTION_NAMES, MultiDrugPharmaEnv, PharmaInventoryEnv

    if model_path is None:
        model_path = str(Path(__file__).parent / "ppo_pharma_policy")

    model = PPO.load(model_path)

    # Create env
    if drug_id:
        env = PharmaInventoryEnv(drug_id=drug_id, episode_length=episode_length)
    else:
        env = MultiDrugPharmaEnv(episode_length=episode_length)

    ppo_rewards = []
    action_counts = {name: 0 for name in ACTION_NAMES}
    total_wastage = 0.0
    total_shortage = 0.0

    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            ep_reward += reward
            action_counts[ACTION_NAMES[int(action)]] += 1
            total_wastage += info.get("wastage", 0)
            total_shortage += info.get("shortage", 0)

        ppo_rewards.append(ep_reward)

    # ── Random baseline ───────────────────────────────────────────────
    random_rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
        random_rewards.append(ep_reward)

    results = {
        "ppo_mean_reward": float(np.mean(ppo_rewards)),
        "ppo_std_reward": float(np.std(ppo_rewards)),
        "random_mean_reward": float(np.mean(random_rewards)),
        "random_std_reward": float(np.std(random_rewards)),
        "improvement_pct": float(
            (np.mean(ppo_rewards) - np.mean(random_rewards))
            / abs(np.mean(random_rewards))
            * 100
        ) if np.mean(random_rewards) != 0 else 0.0,
        "action_distribution": action_counts,
        "total_wastage": total_wastage,
        "total_shortage": total_shortage,
        "n_episodes": n_episodes,
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"  EVALUATION RESULTS ({n_episodes} episodes)")
        print(f"{'='*60}")
        print(f"  PPO Policy    : {results['ppo_mean_reward']:.2f} +/- {results['ppo_std_reward']:.2f}")
        print(f"  Random Policy : {results['random_mean_reward']:.2f} +/- {results['random_std_reward']:.2f}")
        print(f"  Improvement   : {results['improvement_pct']:.1f}%")
        print(f"\n  Action Distribution (PPO):")
        total_actions = sum(action_counts.values())
        for name, count in action_counts.items():
            pct = count / total_actions * 100 if total_actions > 0 else 0
            bar = "#" * int(pct / 2)
            print(f"    {name:18s}: {count:5d} ({pct:5.1f}%) {bar}")
        print(f"\n  Total Wastage : {total_wastage:.0f} units")
        print(f"  Total Shortage: {total_shortage:.0f} units")
        print(f"{'='*60}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO policy for pharmaceutical inventory management"
    )
    parser.add_argument(
        "--timesteps", type=int, default=50_000,
        help="Total training timesteps (default: 50000)"
    )
    parser.add_argument(
        "--drug", type=str, default=None,
        help="Train on specific drug ID (default: all drugs)"
    )
    parser.add_argument(
        "--episodes", type=int, default=90,
        help="Episode length in days (default: 90)"
    )
    parser.add_argument(
        "--eval", action="store_true",
        help="Run evaluation after training"
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Only evaluate (skip training, use existing model)"
    )

    args = parser.parse_args()

    if args.eval_only:
        evaluate(drug_id=args.drug, episode_length=args.episodes)
    else:
        model = train(
            timesteps=args.timesteps,
            drug_id=args.drug,
            episode_length=args.episodes,
        )
        if args.eval:
            evaluate(drug_id=args.drug, episode_length=args.episodes)


if __name__ == "__main__":
    main()
